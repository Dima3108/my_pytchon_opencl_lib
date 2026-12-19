using cstorchvk.autograd;
using cstorchvk.core;
using Silk.NET.Vulkan;
using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
namespace cstorchvk.compiler
{
    public enum ActivationOpType : uint
    {
        Sin = 0,
        Cos = 1,
        Tanh = 2,
        ReLU = 3,
        ELU = 4,
        Sigmoid = 5,
        SiLU = 6,
        GELU = 7
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct ActivationPushConstants
    {
        public uint Count;
        public uint OpType;
        public float Alpha;
    }

    /// <summary>
    /// Диспетчер глобальных операций библиотеки cstorchvk (аналог NnClGlob).
    /// </summary>
    public unsafe class NnVkGlob
    {
        private readonly VirtualDevice _device;
        private readonly Dictionary<string, VulkanKernel> _kernels = new();

        public VirtualDevice Device => _device;

        public NnVkGlob(VirtualDevice device, string spvKernelsDir)
        {
            _device = device ?? throw new ArgumentNullException(nameof(device));
            LoadStaticKernels("vulkan_kernels");
        }

        private unsafe void LoadStaticKernels(string spvDir)
        {
            if (!Directory.Exists(spvDir))
                throw new DirectoryNotFoundException($"Директория со скомпилированными SPIR-V ядрами не найдена: {spvDir}");

            string suffix = _device.DefaultDataType == DataType.Float16 ? "f16" : "f32";

            // 1. Базовые активации (Slang-модуль: содержит 2 точки входа внутри одного .spv)
            string actPath = Path.Combine(spvDir, $"base_activations_functions_{suffix}.spv");
            if (File.Exists(actPath))
            {


                _kernels["activation_forward"] = JITProgramCache.LoadFromCompiledFile(_device, actPath, new[]{"activation_forward"},
                    bindingCount:2, pushConstantSize: (uint)sizeof(ActivationPushConstants)) ["activation_forward"];
                _kernels["activation_backward"]  = JITProgramCache.LoadFromCompiledFile(_device, actPath, new[] { "activation_backward" },
                    bindingCount: 3, pushConstantSize: (uint)sizeof(ActivationPushConstants))["activation_backward"];
            }

            // 2. Распределенный RMSNorm (GLSL-модуль: точка входа "main", 7 bindings [0..6])
            string rmsPath = Path.Combine(spvDir, $"rmsnorm_tp_{suffix}.spv");
            if (File.Exists(rmsPath))
            {
                var rmsKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    rmsPath,
                    new[] { "main" },
                    bindingCount: 7,
                    pushConstantSize: (uint)sizeof(RmsNormPushConstants));

                _kernels["rmsnorm_tp"] = rmsKernels["main"];
            }

            // 3. Распределенный Softmax (GLSL-модуль: точка входа "main", 4 bindings [0..3])
            string softmaxPath = Path.Combine(spvDir, "softmax_tp.spv");
            if (File.Exists(softmaxPath))
            {
                var softKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    softmaxPath,
                    new[] { "main" },
                    bindingCount: 4,
                    pushConstantSize: (uint)sizeof(SoftmaxPushConstants));

                _kernels["softmax_tp"] = softKernels["main"];
            }

            string reduce_scatter_sum = Path.Combine(spvDir, $"tp_collectives_{suffix}.spv");
            if (File.Exists(reduce_scatter_sum))
            {
                var redKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    reduce_scatter_sum,
                    new[] { "all_gather_scatter_to_shared", "all_gather_copy_from_shared", "reduce_scatter_write_shared", "reduce_scatter_sum_shard" },
                    bindingCount: 2,
                    pushConstantSize: 8); // 2 * sizeof(uint)
                foreach (var key in redKernels.Keys)
                {
                    _kernels[key] = redKernels[key];
                }
                // _kernels["all_gather_scatter_to_shared"] = redKernels["all_gather_scatter_to_shared"];
            }
            string reduceColsPath = Path.Combine(spvDir, $"reduce_cols_{suffix}.spv");
            string genericSuffix = _device.DefaultDataType == DataType.Float16 ? "<half>" : "<float>";
            if (File.Exists(reduceColsPath))
            {
                var recolsKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    reduceColsPath,
                    new[] { $"main" },
                    bindingCount: 2,
                    pushConstantSize: 8); // 2 * sizeof(uint)

                _kernels["reduce_cols_sum"] = recolsKernels["main"];
            }
            string msePath = Path.Combine(spvDir, $"mse_loss_{suffix}.spv");
            if (File.Exists(msePath))
            {
                var mseKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    msePath,
                    new[] { "mse_partial_sq_diff", "mse_backward" },
                    bindingCount: 3,
                    pushConstantSize: 8);

                _kernels["mse_partial_sq_diff"] = mseKernels["mse_partial_sq_diff"];
                _kernels["mse_backward"] = mseKernels["mse_backward"];
            }
            string bmmPermutePath = Path.Combine(spvDir, $"bmm_permute_tiled_{suffix}.spv");
            if (File.Exists(bmmPermutePath))
            {
                var bmmKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    bmmPermutePath,
                    new[] { $"main" },
                    bindingCount: 4,
                    pushConstantSize: 36); // 2 * sizeof(uint)

               _kernels["bmm_permute_tiled"] = bmmKernels["main"];
            }
            /*string bmmPermutePath = Path.Combine(spvDir, $"bmm_tiled_4x4_{suffix}.spv");
            if (File.Exists(bmmPermutePath))
            {
                var bmmKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    bmmPermutePath,
                    new[] { "main" },
                    bindingCount: 4,
                    pushConstantSize: (uint)sizeof(BmmPushConstants)); 

                _kernels["bmm_permute_tiled"] = bmmKernels["main"];
            }*/

            string adamwPath = Path.Combine(spvDir, $"adamw_{suffix}.spv");
            if (File.Exists(adamwPath))
            {
                var adamKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    adamwPath,
                    new[] { "adamw_step" },
                    bindingCount: 4,
                    pushConstantSize: 32); // 8 полей по 4 байта

                _kernels["adamw_step"] = adamKernels["adamw_step"];
            }
            string layoutOpsPath = Path.Combine(spvDir, $"tensor_layout_ops_{suffix}.spv");
            if (File.Exists(layoutOpsPath))
            {
                var layoutKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    layoutOpsPath,
                    new[] {  "rope_apply" },
                    bindingCount: 2,
                    pushConstantSize: 64); // Максимум из PermutePushConstants (56 байт) и RopePushConstants (24 байта)

               // _kernels["tensor_permute"] = layoutKernels["tensor_permute"];
                _kernels["rope_apply"] = layoutKernels["rope_apply"];
            }
            string permuteLayoutPath= Path.Combine(spvDir, $"tensor_permute_{ suffix}.spv");
            if (File.Exists(layoutOpsPath))
            {
                var layoutKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    layoutOpsPath,
                    new[] { "tensor_permute" },
                    bindingCount: 3,
                    pushConstantSize: 8); // Максимум из PermutePushConstants (56 байт) и RopePushConstants (24 байта)

                 _kernels["tensor_permute"] = layoutKernels["tensor_permute"];
               // _kernels["rope_apply"] = layoutKernels["rope_apply"];
            }
            // 5. FlashAttention Forward (GLSL: точка входа "main", 5 bindings [0..4], PushConstants = 20 байт)
            string flashFwdPath = Path.Combine(spvDir, $"flash_attention_fwd_{suffix}.spv");
            if (File.Exists(flashFwdPath))
            {
                var fwdKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    flashFwdPath,
                    new[] { "main" },
                    bindingCount: 5,
                    pushConstantSize: (uint)sizeof(FlashAttnFwdPushConstants)); // 20 байт

                _kernels["flash_attention_fwd"] = fwdKernels["main"];
            }

            // 6. FlashAttention Backward (GLSL: точка входа "main", 10 bindings [0..9], PushConstants = 24 байта)
            string flashBwdPath = Path.Combine(spvDir, $"flash_attention_bwd_{suffix}.spv");
            if (File.Exists(flashBwdPath))
            {
                var bwdKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    flashBwdPath,
                    new[] { "main" },
                    bindingCount: 10,
                    pushConstantSize: (uint)sizeof(FlashAttnBwdPushConstants)); // 24 байта

                _kernels["flash_attention_bwd"] = bwdKernels["main"];
            }
            string binOpsPath = Path.Combine(spvDir, $"elementwise_binary_{suffix}.spv");
            if (File.Exists(binOpsPath))
            {
                // Загружаем forward с bindingCount: 3
                _kernels["binary_forward"] = JITProgramCache.LoadFromCompiledFile(
                    _device, binOpsPath, new[] { "binary_forward" }, bindingCount: 3, pushConstantSize: 8)["binary_forward"];

                // Загружаем backward с bindingCount: 5 (файл возьмется из _spirvCache)
                _kernels["binary_mul_backward"] = JITProgramCache.LoadFromCompiledFile(
                    _device, binOpsPath, new[] { "binary_mul_backward" }, bindingCount: 5, pushConstantSize: 8)["binary_mul_backward"];

            }
            // Embedding (Slang)
            string embPath = Path.Combine(spvDir, $"embedding_{suffix}.spv");
            if (File.Exists(embPath))
            {
                var embKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    embPath,
                    new[] { "embedding_forward", "embedding_backward" },
                    bindingCount: 3,
                    pushConstantSize: 12);

                _kernels["embedding_forward"] = embKernels["embedding_forward"];
                _kernels["embedding_backward"] = embKernels["embedding_backward"];
            }

            // CrossEntropyLoss (GLSL)
            string cePath = Path.Combine(spvDir, $"cross_entropy_tp_{suffix}.spv");
            if (File.Exists(cePath))
            {
                var ceKernels = JITProgramCache.LoadFromCompiledFile(
                    _device, cePath, new[] { "main" }, bindingCount: 5, pushConstantSize: (uint)sizeof(CrossEntropyPushConstants));
                _kernels["cross_entropy_tp"] = ceKernels["main"];
            }

            // 7. RWKV Token Shift (Slang: 2 точки входа, max 5 bindings, PushConstants = 16 байт)
            string tokenShiftPath = Path.Combine(spvDir, $"rwkv_token_shift_{suffix}.spv");
            if (File.Exists(tokenShiftPath))
            {
                var tsKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    tokenShiftPath,
                    new[] { "token_shift_forward", "token_shift_backward", "token_shift_save_last" },
                    bindingCount: 5,
                    pushConstantSize: 16); // 4 * sizeof(uint)

                _kernels["token_shift_forward"] = tsKernels["token_shift_forward"];
                _kernels["token_shift_backward"] = tsKernels["token_shift_backward"];

                _kernels["token_shift_save_last"] = tsKernels["token_shift_save_last"];
            }

            // 8. RWKV-5 WKV Recurrent Kernel (Slang: 2 точки входа, max 11 bindings, PushConstants = 20 байт)
            string wkv5Path = Path.Combine(spvDir, $"rwkv5_wkv_{suffix}.spv");
            if (File.Exists(wkv5Path))
            {
                var wkvKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    wkv5Path,
                    new[] { "wkv5_forward", "wkv5_backward" },
                    bindingCount: 11,
                    pushConstantSize: 20); // 5 * sizeof(uint)

                _kernels["wkv5_forward"] = wkvKernels["wkv5_forward"];
                _kernels["wkv5_backward"] = wkvKernels["wkv5_backward"];
            }
            // 9. KV-Cache Write (Slang: 1 точка входа, 4 bindings, PushConstants = 20 байт)
            string kvCachePath = Path.Combine(spvDir, $"kv_cache_update_{suffix}.spv");
            if (File.Exists(kvCachePath))
            {
                var kvKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    kvCachePath,
                    new[] { "kv_cache_write" },
                    bindingCount: 4,
                    pushConstantSize: 20); // 5 * sizeof(uint)

                _kernels["kv_cache_write"] = kvKernels["kv_cache_write"];
            }
            string zeroRmsPath = Path.Combine(spvDir, "zero_rmsnorm_tp.spv");
            if (File.Exists(zeroRmsPath))
            {
                var zeroRmsKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    zeroRmsPath,
                    new[] { "main" },
                    bindingCount: 7,
                    pushConstantSize: (uint)sizeof(RmsNormPushConstants));

                _kernels["zero_rmsnorm_tp"] = zeroRmsKernels["main"];
            }
            string scaledEmbPath = Path.Combine(spvDir, $"scaled_embedding_{suffix}.spv");
            if (File.Exists(scaledEmbPath))
            {
                var sEmbKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    scaledEmbPath,
                    new[] { "scaled_embedding_forward", "scaled_embedding_backward" },
                    bindingCount: 3,
                    pushConstantSize: 16); // 3 uint + 1 float = 16 байт

                _kernels["scaled_embedding_forward"] = sEmbKernels["scaled_embedding_forward"];
                _kernels["scaled_embedding_backward"] = sEmbKernels["scaled_embedding_backward"];
            }
            string softcapPath = Path.Combine(spvDir, $"softcap_{suffix}.spv");
            if (File.Exists(softcapPath))
            {
                var scKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    softcapPath,
                    new[] { "softcap_forward", "softcap_backward" },
                    bindingCount: 3,
                    pushConstantSize: 8); // uint + float = 8 байт

                _kernels["softcap_forward"] = scKernels["softcap_forward"];
                _kernels["softcap_backward"] = scKernels["softcap_backward"];
            }
            string ssmPath = Path.Combine(spvDir, $"linear_memory_ssm_{suffix}.spv");
            if (File.Exists(ssmPath))
            {
                var ssmKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    ssmPath,
                    new[] { "ssm_state_scan", "ssm_readout_fwd", "ssm_backward_scan", "ssm_readout_bwd" },
                    bindingCount: 10,
                    pushConstantSize: 20); // 5 * sizeof(uint)

                _kernels["ssm_state_scan"] = ssmKernels["ssm_state_scan"];
                _kernels["ssm_readout_fwd"] = ssmKernels["ssm_readout_fwd"];
                _kernels["ssm_backward_scan"] = ssmKernels["ssm_backward_scan"];
                _kernels["ssm_readout_bwd"] = ssmKernels["ssm_readout_bwd"];
            }
            string conv1dPath = Path.Combine(spvDir, $"causal_conv1d_{suffix}.spv");
            if (File.Exists(conv1dPath))
            {
                var convKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    conv1dPath,
                    new[] { "conv1d_forward", "conv1d_backward" },
                    bindingCount: 7,
                    pushConstantSize: 16); // 4 * sizeof(uint)

                _kernels["conv1d_forward"] = convKernels["conv1d_forward"];
                _kernels["conv1d_backward"] = convKernels["conv1d_backward"];
            }
            string dropPath = Path.Combine(spvDir, $"dropout_{suffix}.spv");
            if (File.Exists(dropPath))
            {
                var dropKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    dropPath,
                    new[] { "dropout_forward", "dropout_backward" },
                    bindingCount: 5,
                    pushConstantSize: 16); // uint + uint + float + float

                _kernels["dropout_forward"] = dropKernels["dropout_forward"];
                _kernels["dropout_backward"] = dropKernels["dropout_backward"];
            }
            string naCePath = Path.Combine(spvDir, $"na_softmax_nll_{suffix}.spv");
            if (File.Exists(naCePath))
            {
                var naCeKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    naCePath,
                    new[] { "na_ce_forward", "na_ce_backward" },
                    bindingCount: 6,
                    pushConstantSize: 36); // 7 uint + 2 float = 36 байт

                _kernels["na_ce_forward"] = naCeKernels["na_ce_forward"];
                _kernels["na_ce_backward"] = naCeKernels["na_ce_backward"];
            }
            string clipPath = Path.Combine(spvDir, $"grad_clip_{suffix}.spv");
            if (File.Exists(clipPath))
            {
                var clipKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    clipPath,
                    new[] { "grad_norm_sq", "grad_scale" },
                    bindingCount: 2,
                    pushConstantSize: 8); // uint + float = 8 байт

                _kernels["grad_norm_sq"] = clipKernels["grad_norm_sq"];
                _kernels["grad_scale"] = clipKernels["grad_scale"];
            }
            string monarchPath = Path.Combine(spvDir, $"monarch_linear_{suffix}.spv");
            if (File.Exists(monarchPath))
            {
                var mKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    monarchPath,
                    new[] { "monarch_forward", "monarch_backward_x", "monarch_backward_weights" },
                    bindingCount: 10,
                    pushConstantSize: 32); // 8 * sizeof(uint)

                _kernels["monarch_forward"] = mKernels["monarch_forward"];
                _kernels["monarch_backward_x"] = mKernels["monarch_backward_x"];
                _kernels["monarch_backward_weights"] = mKernels["monarch_backward_weights"];
            }
            string bellFwdPath = Path.Combine(spvDir, $"bell_flash_attention_fwd_{suffix}.spv");
            if (File.Exists(bellFwdPath))
            {
                var k = JITProgramCache.LoadFromCompiledFile(_device, bellFwdPath, new[] { "main" }, bindingCount: 5, pushConstantSize: 44);
                _kernels["bell_flash_attention_fwd"] = k["main"];
            }

            string bellBwdPath = Path.Combine(spvDir, $"bell_flash_attention_bwd_{suffix}.spv");
            if (File.Exists(bellBwdPath))
            {
                var k = JITProgramCache.LoadFromCompiledFile(_device, bellBwdPath, new[] { "main" }, bindingCount: 10, pushConstantSize: 28);
                _kernels["bell_flash_attention_bwd"] = k["main"];
            }

            string bmmTiledPath = Path.Combine(spvDir, $"bmm_tiled_{suffix}.spv");
            if (File.Exists(bmmTiledPath))
            {
                var bmmKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    bmmTiledPath,
                    new[] { "main" },
                    bindingCount: 3,      // Только A, B, C
                    pushConstantSize: 32); // 8 * sizeof(uint)

                _kernels["bmm_tiled"] = bmmKernels["main"];
            }
            string addBiasPath = Path.Combine(spvDir, $"add_bias_{suffix}.spv");
            if (File.Exists(addBiasPath))
            {
                var biasKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    addBiasPath,
                    new[] { "main" },
                    bindingCount: 3,
                    pushConstantSize: 8); // 2 * sizeof(uint)

                _kernels["add_bias"] = biasKernels["main"];
            }

        }


        // ====================================================================
        // УНИВЕРСАЛЬНЫЕ АКТИВАЦИИ (SLANG)
        // ====================================================================

        public Tensor RunActivation(Tensor x, ActivationOpType opType, float alpha = 1.0f, string opId = "act")
        {
            var kernel = _kernels["activation_forward"];
            var y = new Tensor(x.Shape, _device, $"{opId}_{opType}_y", requiresGrad: x.RequiresGrad);

            const uint localSize = 256;

            _device.Dispatch(
                kernel,
                buffers: new[] { x.DataBuffer, y.DataBuffer },
                getWorkGroups: devIdx =>
                {
                    uint shardElems = (uint)x.DataBuffer.ShardElementCounts[devIdx];
                    uint groupsX = (shardElems + localSize - 1) / localSize;
                    return (groupsX, 1, 1);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    var pc = new ActivationPushConstants
                    {
                        Count = (uint)x.DataBuffer.ShardElementCounts[devIdx],
                        OpType = (uint)opType,
                        Alpha = alpha
                    };
                    *(ActivationPushConstants*)ptr = pc;
                },
                pushConstantSize: (uint)sizeof(ActivationPushConstants)
            );

            // Привязка к графу Autograd (когда подключим классы Op)
            if (y.RequiresGrad) y.Creator = new ActivationOp(x, y, opType, alpha, this);

            return y;
        }

        public Tensor RunActivationBackward(Tensor x, Tensor gradOutput, ActivationOpType opType, float alpha = 1.0f, string opId = "act_bwd")
        {
            var kernel = _kernels["activation_backward"];
            var gradInput = new Tensor(x.Shape, _device, $"{opId}_{opType}_grad_x", requiresGrad: false);

            const uint localSize = 256;

            _device.Dispatch(
                kernel,
                buffers: new[] { x.DataBuffer, gradOutput.DataBuffer, gradInput.DataBuffer },
                getWorkGroups: devIdx =>
                {
                    uint shardElems = (uint)x.DataBuffer.ShardElementCounts[devIdx];
                    uint groupsX = (shardElems + localSize - 1) / localSize;
                    return (groupsX, 1, 1);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    var pc = new ActivationPushConstants
                    {
                        Count = (uint)x.DataBuffer.ShardElementCounts[devIdx],
                        OpType = (uint)opType,
                        Alpha = alpha
                    };
                    *(ActivationPushConstants*)ptr = pc;
                },
                pushConstantSize: (uint)sizeof(ActivationPushConstants)
            );

            return gradInput;
        }

        // Удобные обертки для пользователя
        public Tensor Sin(Tensor x, string id = "sin") => RunActivation(x, ActivationOpType.Sin, 1f, id);
        public Tensor Cos(Tensor x, string id = "cos") => RunActivation(x, ActivationOpType.Cos, 1f, id);
        public Tensor Tanh(Tensor x, string id = "tanh") => RunActivation(x, ActivationOpType.Tanh, 1f, id);
        public Tensor ReLU(Tensor x, string id = "relu") => RunActivation(x, ActivationOpType.ReLU, 1f, id);
        public Tensor ELU(Tensor x, float alpha = 1.0f, string id = "elu") => RunActivation(x, ActivationOpType.ELU, alpha, id);
        public Tensor Sigmoid(Tensor x, string id = "sigmoid") => RunActivation(x, ActivationOpType.Sigmoid, 1f, id);
        public Tensor SiLU(Tensor x, string id = "silu") => RunActivation(x, ActivationOpType.SiLU, 1f, id);
        public Tensor GELU(Tensor x, string id = "gelu") => RunActivation(x, ActivationOpType.GELU, 1f, id);

        // ====================================================================
        // ДИНАМИЧЕСКАЯ АККУМУЛЯЦИЯ ГРАДИЕНТОВ (JIT GLSL)
        // ====================================================================

        public void AccumulateGradients(Tensor[] opInputs, Tensor[] inputGrads)
        {
            if (opInputs == null || inputGrads == null) return;

            int pairLimit = Math.Min(opInputs.Length, inputGrads.Length);
            var validPairs = new List<(Tensor TargetGrad, Tensor SourceGrad)>(pairLimit);

            for (int i = 0; i < pairLimit; i++)
            {
                var input = opInputs[i];
                var grad = inputGrads[i];
                if (input == null || !input.RequiresGrad || grad == null) continue;

                input.InitGradient();
                validPairs.Add((input.Grad!, grad));
            }

            int count = validPairs.Count;
            if (count == 0) return;

            string kernelName = $"accum_grad_fused_{count}";
            string glslSource = GenerateAccumulateGlsl(count, _device.DefaultDataType);
#if false
            Console.WriteLine($"\n{glslSource}\n");
#endif
            var compiled = JITProgramCache.CompileFromSource(
                _device,
                glslSource,
                ShaderLanguage.GLSL,
                new[] { "main" },
                bindingCount: (uint)(count * 2),
                pushConstantSize: (uint)(count * sizeof(uint))
            );

            VulkanKernel kernel = compiled["main"];

            // Собираем плоский список буферов: [t0, s0, t1, s1, ...]
            var buffers = new VirtualBuffer[count * 2];
            for (int p = 0; p < count; p++)
            {
                buffers[p * 2] = validPairs[p].TargetGrad.DataBuffer;
                buffers[p * 2 + 1] = validPairs[p].SourceGrad.DataBuffer;
            }

            const uint localSize = 256;

            _device.Dispatch(
                kernel,
                buffers: buffers,
                getWorkGroups: devIdx =>
                {
                    long maxShardLen = 0;
                    for (int p = 0; p < count; p++)
                    {
                        long len = validPairs[p].TargetGrad.DataBuffer.ShardElementCounts[devIdx];
                        if (len > maxShardLen) maxShardLen = len;
                    }
                    uint groupsX = (uint)((maxShardLen + localSize - 1) / localSize);
                    return (groupsX, 1, 1);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    uint* pLens = (uint*)ptr;
                    for (int p = 0; p < count; p++)
                    {
                        pLens[p] = (uint)validPairs[p].TargetGrad.DataBuffer.ShardElementCounts[devIdx];
                    }
                },
                pushConstantSize: (uint)(count * sizeof(uint))
            );
        }

        private static string GenerateAccumulateGlsl(int pairCount, DataType dataType)
        {
            var sb = new StringBuilder();
            sb.AppendLine("#version 450");
            if (dataType == DataType.Float16)
            {
                sb.AppendLine("#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require");
            }
            sb.AppendLine("layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;");

            string scalarType = dataType == DataType.Float16 ? "float16_t" : "float";

            for (int p = 0; p < pairCount; p++)
            {
                sb.AppendLine($"layout(std430, binding = {p * 2}) buffer TargetBuf{p} {{ {scalarType} t{p}[]; }};");
                sb.AppendLine($"layout(std430, binding = {p * 2 + 1}) readonly buffer SourceBuf{p} {{ {scalarType} s{p}[]; }};");
            }

            sb.AppendLine("layout(push_constant) uniform PushConsts {");

            for (int p = 0; p < pairCount; p++)
            {
                sb.AppendLine($"    uint len{p};");
            }
            sb.AppendLine("} pc;");
            sb.AppendLine("void main() {");
            sb.AppendLine("    uint tid = gl_GlobalInvocationID.x;");
            for (int p = 0; p < pairCount; p++)
            {
                sb.AppendLine($"    if (tid < pc.len{p}) {{ t{p}[tid] += s{p}[tid]; }}");
            }
            sb.AppendLine("}");
            return sb.ToString();
        }
        [StructLayout(LayoutKind.Sequential)]
        public struct RmsNormPushConstants
        {
            public uint NumRows;
            public uint ShardDim;
            public uint TotalDModel;
            public uint DeviceIndex;
            public uint DeviceCount;
            public uint Mode;
            public float Eps;
        }
        // Отдельный метод ZeroRmsNorm в NnVkGlob (использует ядро "zero_rmsnorm_tp"):
        public Tensor ZeroRmsNorm(Tensor x, Tensor gamma, string layerId, float eps = 1e-6f)
            => RmsNormCore(x, gamma, layerId, eps, "zero_rmsnorm_tp");
        public unsafe Tensor RmsNorm(Tensor x, Tensor gamma, string layerId, float eps = 1e-6f)
        {
            return RmsNormCore(x, gamma, layerId, eps);
            uint totalDModel = (uint)x.Shape[^1];
            uint numRows = (uint)(x.Size / totalDModel);
            bool reqGrad = x.RequiresGrad || gamma.RequiresGrad;

            var y = new Tensor(x.Shape, _device, $"{layerId}.rmsnorm_y", requiresGrad: reqGrad);

            // Буфер под invRms (по 1 значению на каждую строку батча на каждом GPU)
            var invRmsCache = _device.CreateFloatBuffer(
                $"{layerId}.inv_rms_cache",
                numRows * (uint)_device.DeviceCount,
                MemoryAccess.DeviceOnly);

            // Общий межкартовый буфер в системной памяти размером [numRows * DeviceCount]
            long sharedBytes = (long)numRows * _device.DeviceCount * sizeof(float);
            var sharedComm = _device.GetOrCreateSharedBuffer("global_tp_reduction_scratchpad", sharedBytes);

            var kernel = _kernels["rmsnorm_tp"];

            // --- STAGE 1: Каждая карта считает сумму квадратов своего куска строки и пишет в sharedComm ---
            _device.DispatchWithShared(
                kernel,
                deviceBuffers: new[] { x.DataBuffer, gamma.DataBuffer, y.DataBuffer, invRmsCache, x.DataBuffer, x.DataBuffer },
                sharedBuffer: sharedComm,
                getWorkGroups: _ => (numRows, 1, 1),
                getPushConstants: (devIdx, ptr) =>
                {
                    *(RmsNormPushConstants*)ptr = new RmsNormPushConstants
                    {
                        NumRows = numRows,
                        ShardDim = (uint)(x.DataBuffer.ShardElementCounts[devIdx] / numRows),
                        TotalDModel = totalDModel,
                        DeviceIndex = (uint)devIdx,
                        DeviceCount = (uint)_device.DeviceCount,
                        Mode = 1,
                        Eps = eps
                    };
                },
                pushConstantSize: (uint)sizeof(RmsNormPushConstants)
            );
            // Внутри DispatchWithShared сработал WaitForFences по всем GPU -> данные в sharedComm консистентны!

            // --- STAGE 2: Каждая карта читает все ячейки sharedComm, суммирует и нормализует свой кусок ---
            _device.DispatchWithShared(
                kernel,
                deviceBuffers: new[] { x.DataBuffer, gamma.DataBuffer, y.DataBuffer, invRmsCache, x.DataBuffer, x.DataBuffer },
                sharedBuffer: sharedComm,
                getWorkGroups: _ => (numRows, 1, 1),
                getPushConstants: (devIdx, ptr) =>
                {
                    *(RmsNormPushConstants*)ptr = new RmsNormPushConstants
                    {
                        NumRows = numRows,
                        ShardDim = (uint)(x.DataBuffer.ShardElementCounts[devIdx] / numRows),
                        TotalDModel = totalDModel,
                        DeviceIndex = (uint)devIdx,
                        DeviceCount = (uint)_device.DeviceCount,
                        Mode = 2,
                        Eps = eps
                    };
                },
                pushConstantSize: (uint)sizeof(RmsNormPushConstants)
            );

            if (reqGrad) y.Creator = new RMSNormOp(x, gamma, y, invRmsCache, this, layerId);
            return y;
        }
        #region RSNORMCORE
        public unsafe Tensor RmsNormCore(Tensor x, Tensor gamma, string layerId, float eps = 1e-6f, string kernel_name = "rmsnorm_tp")
        {
            uint totalDModel = (uint)x.Shape[^1];
            uint numRows = (uint)(x.Size / totalDModel);
            bool reqGrad = x.RequiresGrad || gamma.RequiresGrad;

            var y = new Tensor(x.Shape, _device, $"{layerId}.rmsnorm_y", requiresGrad: reqGrad);
            var dtype = _device.DefaultDataType;
            if (dtype == DataType.Float16)
                eps = 1e-5f;
            // Буфер под invRms (по 1 значению на каждую строку батча на каждом GPU)
            var invRmsCache = _device.CreateFloatBuffer(
                $"{layerId}.inv_rms_cache",
                numRows * (uint)_device.DeviceCount,
                MemoryAccess.DeviceOnly);

            // Общий межкартовый буфер в системной памяти размером [numRows * DeviceCount]
            long sharedBytes = (long)numRows * _device.DeviceCount * sizeof(float);
            var sharedComm = _device.GetOrCreateSharedBuffer($"{layerId}.global_tp_reduction_scratchpad", sharedBytes);

            var kernel = _kernels[kernel_name];

            // --- STAGE 1: Каждая карта считает сумму квадратов своего куска строки и пишет в sharedComm ---
            _device.DispatchWithShared(
                kernel,
                deviceBuffers: new[] { x.DataBuffer, gamma.DataBuffer, y.DataBuffer, invRmsCache, x.DataBuffer, x.DataBuffer },
                sharedBuffer: sharedComm,
                getWorkGroups: _ => (numRows, 1, 1),
                getPushConstants: (devIdx, ptr) =>
                {
                    *(RmsNormPushConstants*)ptr = new RmsNormPushConstants
                    {
                        NumRows = numRows,
                        ShardDim = (uint)(x.DataBuffer.ShardElementCounts[devIdx] / numRows),
                        TotalDModel = totalDModel,
                        DeviceIndex = (uint)devIdx,
                        DeviceCount = (uint)_device.DeviceCount,
                        Mode = 1,
                        Eps = eps
                    };
                },
                pushConstantSize: (uint)sizeof(RmsNormPushConstants)
            );
            // Внутри DispatchWithShared сработал WaitForFences по всем GPU -> данные в sharedComm консистентны!

            // --- STAGE 2: Каждая карта читает все ячейки sharedComm, суммирует и нормализует свой кусок ---
            _device.DispatchWithShared(
                kernel,
                deviceBuffers: new[] { x.DataBuffer, gamma.DataBuffer, y.DataBuffer, invRmsCache, x.DataBuffer, x.DataBuffer },
                sharedBuffer: sharedComm,
                getWorkGroups: _ => (numRows, 1, 1),
                getPushConstants: (devIdx, ptr) =>
                {
                    *(RmsNormPushConstants*)ptr = new RmsNormPushConstants
                    {
                        NumRows = numRows,
                        ShardDim = (uint)(x.DataBuffer.ShardElementCounts[devIdx] / numRows),
                        TotalDModel = totalDModel,
                        DeviceIndex = (uint)devIdx,
                        DeviceCount = (uint)_device.DeviceCount,
                        Mode = 2,
                        Eps = eps
                    };
                },
                pushConstantSize: (uint)sizeof(RmsNormPushConstants)
            );

            if (reqGrad) y.Creator = new RMSNormOp(x, gamma, y, invRmsCache, this, layerId);
            return y;
        }
        #endregion
        public unsafe (Tensor gradX, Tensor gradGamma) RmsNormBackward(
    Tensor gradOutput,
    Tensor x,
    Tensor gamma,
    VirtualBuffer invRmsCache,
    string layerId)
        {
            uint totalDModel = (uint)x.Shape[^1];
            uint numRows = (uint)(x.Size / totalDModel);

            var gradX = new Tensor(x.Shape, _device, $"{layerId}.rms_bwd_grad_x", requiresGrad: false);
            var gradGamma = new Tensor(gamma.Shape, _device, $"{layerId}.rms_bwd_grad_gamma", requiresGrad: false);

            // Временный шардированный буфер под частичные градиенты gamma по строкам [numRows, totalDModel]
            var gradGammaPart = _device.CreateFloatBuffer($"{layerId}.rms_grad_gamma_part", x.Size, MemoryAccess.DeviceOnly);

            long sharedBytes = (long)numRows * _device.DeviceCount * sizeof(float);
            var sharedComm = _device.GetOrCreateSharedBuffer("global_tp_reduction_scratchpad", sharedBytes);

            var kernel = _kernels["rmsnorm_tp"];

            // 1. STAGE 3: Считаем gradGammaPart и локальное скалярное произведение -> пишем в sharedComm
            _device.DispatchWithShared(
                kernel,
                deviceBuffers: new[] { gradOutput.DataBuffer, x.DataBuffer, gamma.DataBuffer, invRmsCache, gradX.DataBuffer, gradGammaPart },
                sharedBuffer: sharedComm,
                getWorkGroups: _ => (numRows, 1, 1),
                getPushConstants: (devIdx, ptr) =>
                {
                    *(RmsNormPushConstants*)ptr = new RmsNormPushConstants
                    {
                        NumRows = numRows,
                        ShardDim = (uint)(x.DataBuffer.ShardElementCounts[devIdx] / numRows),
                        TotalDModel = totalDModel,
                        DeviceIndex = (uint)devIdx,
                        DeviceCount = (uint)_device.DeviceCount,
                        Mode = 3,
                        Eps = 1e-6f
                    };
                },
                pushConstantSize: (uint)sizeof(RmsNormPushConstants)
            );

            // 2. STAGE 4: Читаем суммы из sharedComm и вычисляем gradX
            _device.DispatchWithShared(
                kernel,
                deviceBuffers: new[] { gradOutput.DataBuffer, x.DataBuffer, gamma.DataBuffer, invRmsCache, gradX.DataBuffer, gradGammaPart },
                sharedBuffer: sharedComm,
                getWorkGroups: _ => (numRows, 1, 1),
                getPushConstants: (devIdx, ptr) =>
                {
                    *(RmsNormPushConstants*)ptr = new RmsNormPushConstants
                    {
                        NumRows = numRows,
                        ShardDim = (uint)(x.DataBuffer.ShardElementCounts[devIdx] / numRows),
                        TotalDModel = totalDModel,
                        DeviceIndex = (uint)devIdx,
                        DeviceCount = (uint)_device.DeviceCount,
                        Mode = 4,
                        Eps = 1e-6f
                    };
                },
                pushConstantSize: (uint)sizeof(RmsNormPushConstants)
            );

            // 3. Суммируем столбцы gradGammaPart -> gradGamma (локально на каждом GPU без обмена!)
            ReduceColumnsSum(gradGammaPart, gradGamma.DataBuffer, numRows);

            return (gradX, gradGamma);
        }

        #region softmax
        [StructLayout(LayoutKind.Sequential)]
        public struct SoftmaxPushConstants
        {
            public uint NumRows;
            public uint ShardSeqLen;
            public uint DeviceIndex;
            public uint DeviceCount;
            public uint Mode;
        }

        public unsafe Tensor Softmax(Tensor x, int dim = -1, string layerId = "softmax")
        {
            int targetDim = dim == -1 ? x.Shape.Length - 1 : dim;
            if (targetDim != x.Shape.Length - 1)
                throw new NotSupportedException("Softmax поддерживает редукцию только по последней оси.");

            uint seqLen = (uint)x.Shape[^1];
            uint numRows = (uint)(x.Size / seqLen);

            var y = new Tensor(x.Shape, _device, $"{layerId}_y", requiresGrad: x.RequiresGrad);

            // Для Forward нужно по 2 float (max и sum) на каждое устройство для каждой строки
            long sharedBytes = (long)numRows * _device.DeviceCount * 2 * sizeof(float);
            var sharedComm = _device.GetOrCreateSharedBuffer("global_tp_reduction_scratchpad", sharedBytes);

            var kernel = _kernels["softmax_tp"];

            // --- STAGE 1 ---
            _device.DispatchWithShared(
                kernel,
                deviceBuffers: new[] { x.DataBuffer, y.DataBuffer, y.DataBuffer },
                sharedBuffer: sharedComm,
                getWorkGroups: _ => (numRows, 1, 1),
                getPushConstants: (devIdx, ptr) =>
                {
                    *(SoftmaxPushConstants*)ptr = new SoftmaxPushConstants
                    {
                        NumRows = numRows,
                        ShardSeqLen = (uint)(x.DataBuffer.ShardElementCounts[devIdx] / numRows),
                        DeviceIndex = (uint)devIdx,
                        DeviceCount = (uint)_device.DeviceCount,
                        Mode = 1
                    };
                },
                pushConstantSize: (uint)sizeof(SoftmaxPushConstants)
            );

            // --- STAGE 2 ---
            _device.DispatchWithShared(
                kernel,
                deviceBuffers: new[] { x.DataBuffer, y.DataBuffer, y.DataBuffer },
                sharedBuffer: sharedComm,
                getWorkGroups: _ => (numRows, 1, 1),
                getPushConstants: (devIdx, ptr) =>
                {
                    *(SoftmaxPushConstants*)ptr = new SoftmaxPushConstants
                    {
                        NumRows = numRows,
                        ShardSeqLen = (uint)(x.DataBuffer.ShardElementCounts[devIdx] / numRows),
                        DeviceIndex = (uint)devIdx,
                        DeviceCount = (uint)_device.DeviceCount,
                        Mode = 2
                    };
                },
                pushConstantSize: (uint)sizeof(SoftmaxPushConstants)
            );

            if (y.RequiresGrad) y.Creator = new SoftmaxOp(x, y, this);
            return y;
        }

        public unsafe Tensor SoftmaxBackward(Tensor gradOutput, Tensor y, string layerId = "softmax_bwd")
        {
            uint seqLen = (uint)y.Shape[^1];
            uint numRows = (uint)(y.Size / seqLen);

            var gradInput = new Tensor(y.Shape, _device, $"{layerId}_grad_input", requiresGrad: false);

            long sharedBytes = (long)numRows * _device.DeviceCount * sizeof(float);
            var sharedComm = _device.GetOrCreateSharedBuffer("global_tp_reduction_scratchpad", sharedBytes);

            var kernel = _kernels["softmax_tp"];

            // --- STAGE 3 (Backward Stage 1) ---
            _device.DispatchWithShared(
                kernel,
                deviceBuffers: new[] { gradOutput.DataBuffer, y.DataBuffer, gradInput.DataBuffer },
                sharedBuffer: sharedComm,
                getWorkGroups: _ => (numRows, 1, 1),
                getPushConstants: (devIdx, ptr) =>
                {
                    *(SoftmaxPushConstants*)ptr = new SoftmaxPushConstants
                    {
                        NumRows = numRows,
                        ShardSeqLen = (uint)(y.DataBuffer.ShardElementCounts[devIdx] / numRows),
                        DeviceIndex = (uint)devIdx,
                        DeviceCount = (uint)_device.DeviceCount,
                        Mode = 3
                    };
                },
                pushConstantSize: (uint)sizeof(SoftmaxPushConstants)
            );

            // --- STAGE 4 (Backward Stage 2) ---
            _device.DispatchWithShared(
                kernel,
                deviceBuffers: new[] { gradOutput.DataBuffer, y.DataBuffer, gradInput.DataBuffer },
                sharedBuffer: sharedComm,
                getWorkGroups: _ => (numRows, 1, 1),
                getPushConstants: (devIdx, ptr) =>
                {
                    *(SoftmaxPushConstants*)ptr = new SoftmaxPushConstants
                    {
                        NumRows = numRows,
                        ShardSeqLen = (uint)(y.DataBuffer.ShardElementCounts[devIdx] / numRows),
                        DeviceIndex = (uint)devIdx,
                        DeviceCount = (uint)_device.DeviceCount,
                        Mode = 4
                    };
                },
                pushConstantSize: (uint)sizeof(SoftmaxPushConstants)
            );

            return gradInput;
        }

        #endregion
        [StructLayout(LayoutKind.Sequential)]
        private struct ReduceColsPushConstants
        {
            public uint NumRows;
            public uint ShardCols;
        }

        public unsafe void ReduceColumnsSum(VirtualBuffer srcMatrix, VirtualBuffer dstVector, uint numRows)
        {
            var kernel = _kernels["reduce_cols_sum"];
            const uint localSize = 256;

            _device.Dispatch(
                kernel,
                buffers: new[] { srcMatrix, dstVector },
                getWorkGroups: devIdx =>
                {
                    uint shardCols = (uint)dstVector.ShardElementCounts[devIdx];
                    uint groupsX = (shardCols + localSize - 1) / localSize;
                    return (groupsX, 1, 1);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    *(ReduceColsPushConstants*)ptr = new ReduceColsPushConstants
                    {
                        NumRows = numRows,
                        ShardCols = (uint)dstVector.ShardElementCounts[devIdx]
                    };
                },
                pushConstantSize: (uint)sizeof(ReduceColsPushConstants)
            );
        }
        [StructLayout(LayoutKind.Sequential)]
        private struct CollectivePushConstants
        {
            public uint NumRows;
            public uint TotalCols;
            public uint ShardCols;
            public uint ColOffset;
            public uint DeviceIndex;
            public uint DeviceCount;
        }

        /// <summary>
        /// Собирает разрезанную по столбцам матрицу [numRows, totalCols] в полную копию на каждом GPU.
        /// </summary>
        public unsafe VirtualBuffer AllGatherColumns(VirtualBuffer shardedBuf, uint numRows, uint totalCols, string scratchId)
        {
            int n = _device.DeviceCount;
            long totalElems = (long)numRows * totalCols;
            long elemBytes = _device.DefaultDataType == DataType.Float16 ? 2 : 4;

            // Если GPU всего 1, возвращаем исходный буфер без копирования
            if (n == 1) return shardedBuf;

            // Вычисляем смещения столбцов для каждого GPU
            uint[] shardCols = new uint[n];
            uint[] colOffsets = new uint[n];
            uint currentOffset = 0;
            for (int i = 0; i < n; i++)
            {
                shardCols[i] = (uint)(shardedBuf.ShardElementCounts[i] / numRows);
                colOffsets[i] = currentOffset;
                currentOffset += shardCols[i];
            }

            // Локальный буфер на каждом GPU для хранения полной собранной матрицы
            var fullLocalBuf = _device.CreateUniverseBuffer($"{scratchId}_full", totalElems * n, (int)elemBytes, MemoryAccess.DeviceOnly);
            // Общий буфер в системной памяти размером [numRows * totalCols]
            var sharedComm = _device.GetOrCreateSharedBuffer("global_tp_matrix_scratchpad", totalElems * elemBytes);

            const uint localSize = 256;

            // Этап 1: Каждый GPU записывает свои столбцы в sharedComm
            _device.DispatchWithShared(
                _kernels["all_gather_scatter_to_shared"],
                deviceBuffers: new[] { shardedBuf },
                sharedBuffer: sharedComm,
                getWorkGroups: devIdx => ((numRows * shardCols[devIdx] + localSize - 1) / localSize, 1, 1),
                getPushConstants: (devIdx, ptr) =>
                {
                    *(CollectivePushConstants*)ptr = new CollectivePushConstants
                    {
                        NumRows = numRows,
                        TotalCols = totalCols,
                        ShardCols = shardCols[devIdx],
                        ColOffset = colOffsets[devIdx],
                        DeviceIndex = (uint)devIdx,
                        DeviceCount = (uint)n
                    };
                },
                pushConstantSize: (uint)sizeof(CollectivePushConstants)
            );

            // Этап 2: Каждый GPU забирает полную матрицу из sharedComm в свой VRAM
            _device.DispatchWithShared(
                _kernels["all_gather_copy_from_shared"],
                deviceBuffers: new[] { fullLocalBuf },
                sharedBuffer: sharedComm,
                getWorkGroups: _ => (((uint)totalElems + localSize - 1) / localSize, 1, 1),
                getPushConstants: (devIdx, ptr) =>
                {
                    *(CollectivePushConstants*)ptr = new CollectivePushConstants
                    {
                        NumRows = numRows,
                        TotalCols = totalCols,
                        ShardCols = shardCols[devIdx],
                        ColOffset = colOffsets[devIdx],
                        DeviceIndex = (uint)devIdx,
                        DeviceCount = (uint)n
                    };
                },
                pushConstantSize: (uint)sizeof(CollectivePushConstants)
            );

            return fullLocalBuf;
        }

        /// <summary>
        /// Суммирует полные частичные матрицы со всех GPU и раскладывает результат по столбцам в targetShardedBuf.
        /// </summary>
        public unsafe void AllReduceScatterColumns(VirtualBuffer fullPartialPerGpu, VirtualBuffer targetShardedBuf, uint numRows, uint totalCols)
        {
            int n = _device.DeviceCount;
            long matrixElems = (long)numRows * totalCols;
            long elemBytes = _device.DefaultDataType == DataType.Float16 ? 2 : 4;

            if (n == 1)
            {
                _device.CopyBuffer(fullPartialPerGpu, targetShardedBuf);
                return;
            }

            uint[] shardCols = new uint[n];
            uint[] colOffsets = new uint[n];
            uint currentOffset = 0;
            for (int i = 0; i < n; i++)
            {
                shardCols[i] = (uint)(targetShardedBuf.ShardElementCounts[i] / numRows);
                colOffsets[i] = currentOffset;
                currentOffset += shardCols[i];
            }

            // Общий буфер должен вмещать N копий матрицы [N * numRows * totalCols]
            var sharedComm = _device.GetOrCreateSharedBuffer("global_tp_matrix_scratchpad", matrixElems * n * elemBytes);
            const uint localSize = 256;

            // Этап 1: Каждый GPU пишет свою полную частичную матрицу в свой слот sharedComm
            _device.DispatchWithShared(
                _kernels["reduce_scatter_write_shared"],
                deviceBuffers: new[] { fullPartialPerGpu },
                sharedBuffer: sharedComm,
                getWorkGroups: _ => (((uint)matrixElems + localSize - 1) / localSize, 1, 1),
                getPushConstants: (devIdx, ptr) =>
                {
                    *(CollectivePushConstants*)ptr = new CollectivePushConstants
                    {
                        NumRows = numRows,
                        TotalCols = totalCols,
                        ShardCols = shardCols[devIdx],
                        ColOffset = colOffsets[devIdx],
                        DeviceIndex = (uint)devIdx,
                        DeviceCount = (uint)n
                    };
                },
                pushConstantSize: (uint)sizeof(CollectivePushConstants)
            );

            // Этап 2: Каждый GPU суммирует только свои столбцы по всем слотам sharedComm
            _device.DispatchWithShared(
                _kernels["reduce_scatter_sum_shard"],
                deviceBuffers: new[] { targetShardedBuf },
                sharedBuffer: sharedComm,
                getWorkGroups: devIdx => ((numRows * shardCols[devIdx] + localSize - 1) / localSize, 1, 1),
                getPushConstants: (devIdx, ptr) =>
                {
                    *(CollectivePushConstants*)ptr = new CollectivePushConstants
                    {
                        NumRows = numRows,
                        TotalCols = totalCols,
                        ShardCols = shardCols[devIdx],
                        ColOffset = colOffsets[devIdx],
                        DeviceIndex = (uint)devIdx,
                        DeviceCount = (uint)n
                    };
                },
                pushConstantSize: (uint)sizeof(CollectivePushConstants)
            );
        }
        #region Linear
        [StructLayout(LayoutKind.Sequential)]
        private struct BmmPushConstants
        {
            public uint M;
            public uint K;
            public uint N;
            public uint BatchStrideA;
            public uint BatchStrideB;
            public uint BatchStrideC;
            public uint TransA;
            public uint TransB;
            public uint HasBias;
        }

        public unsafe Tensor LinearForward(Tensor x, Tensor w, Tensor bias, string layerId)
        {
            uint batch = (uint)x.Shape[0];
            uint m = (uint)x.Shape[1];
            uint k = (uint)x.Shape[2];
            uint n = (uint)w.Shape[2];

            uint totalRows = batch * m;
            bool reqGrad = x.RequiresGrad || w.RequiresGrad || bias.RequiresGrad;

            var y = new Tensor(new[] { (int)batch, (int)m, (int)n }, _device, $"{layerId}.linear_y", requiresGrad: reqGrad);

            // 1. Собираем вход X на всех GPU (если GPU > 1)
            VirtualBuffer fullX = AllGatherColumns(x.DataBuffer, totalRows, k, $"{layerId}.gather_x");

            // 2. Каждый GPU умножает полный X на свой кусок столбцов W_i + Bias_i
            var kernel = _kernels["bmm_permute_tiled"];
            const uint TS = 16;

            _device.Dispatch(
                kernel,
                buffers: new[] { fullX, w.DataBuffer, y.DataBuffer, bias.DataBuffer },
                getWorkGroups: devIdx =>
                {
                    uint shardN = (uint)(w.DataBuffer.ShardElementCounts[devIdx] / k);
                    uint gx = (shardN + TS - 1) / TS;
                    uint gy = (m + TS - 1) / TS;
                    return (gx, gy, batch);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    uint shardN = (uint)(w.DataBuffer.ShardElementCounts[devIdx] / k);
                    *(BmmPushConstants*)ptr = new BmmPushConstants
                    {
                        M = m,
                        K = k,
                        N = shardN,
                        BatchStrideA = m * k,
                        BatchStrideB = 0, // Веса W имеют Batch = 1 (бродкастинг)
                        BatchStrideC = m * shardN,
                        TransA = 0,
                        TransB = 0,
                        HasBias = 1
                    };
                },
                pushConstantSize: (uint)sizeof(BmmPushConstants)
            );

            if (y.RequiresGrad)
            {
                y.Creator = new LinearOp(x, w, bias, y, this, layerId);
            }

            return y;
        }

        public unsafe (Tensor? gradX, Tensor? gradW, Tensor? gradBias) LinearBackward(
            Tensor gradOutput,
            Tensor x,
            Tensor w,
            Tensor bias,
            string layerId)
        {
            uint batch = (uint)x.Shape[0];
            uint m = (uint)x.Shape[1];
            uint k = (uint)x.Shape[2]; // InFeatures
            uint n = (uint)w.Shape[2]; // OutFeatures
            uint totalRows = batch * m;

            Tensor? gradX = null;
            Tensor? gradW = null;
            Tensor? gradBias = null;

            var bmmKernel = _kernels["bmm_permute_tiled"];
            const uint TS = 16;

            // ------------------------------------------------------------------------
            // 1. gradX = gradOutput * W^T (ось OutFeatures разрезана -> AllReduceScatter)
            // ------------------------------------------------------------------------
            if (x.RequiresGrad)
            {
                gradX = new Tensor(x.Shape, _device, $"{layerId}.linear_grad_x", requiresGrad: false);

                // Временный буфер полной формы [Batch, M, K] на каждом GPU под частичные суммы
                long fullElemsPerGpu = (long)batch * m * k;
                int elemBytes = _device.DefaultDataType == DataType.Float16 ? 2 : 4;
                var partialGradX = _device.CreateUniverseBuffer(
                    $"{layerId}.partial_grad_x",
                    fullElemsPerGpu * _device.DeviceCount,
                    elemBytes,
                    MemoryAccess.DeviceOnly);

                _device.Dispatch(
                    bmmKernel,
                    buffers: new[] { gradOutput.DataBuffer, w.DataBuffer, partialGradX, bias.DataBuffer },
                    getWorkGroups: _ => ((k + TS - 1) / TS, (m + TS - 1) / TS, batch),
                    getPushConstants: (devIdx, ptr) =>
                    {
                        uint shardN = (uint)(w.DataBuffer.ShardElementCounts[devIdx] / k);
                        *(BmmPushConstants*)ptr = new BmmPushConstants
                        {
                            M = m,
                            K = shardN, // Внутренняя ось редукции = локальный кусок OutFeatures
                            N = k,
                            BatchStrideA = m * shardN,
                            BatchStrideB = 0,
                            BatchStrideC = m * k,
                            TransA = 0,
                            TransB = 1, // Транспонируем W на лету!
                            HasBias = 0
                        };
                    },
                    pushConstantSize: (uint)sizeof(BmmPushConstants)
                );

                // Суммируем partialGradX со всех GPU и раскладываем по столбцам K в gradX
                //if(Device.DeviceCount>1)
                AllReduceScatterColumns(partialGradX, gradX.DataBuffer, totalRows, k);
            }

            // ------------------------------------------------------------------------
            // 2. gradW = Sum_Batch(X^T * gradOutput)
            // ------------------------------------------------------------------------
            if (w.RequiresGrad)
            {
                gradW = new Tensor(w.Shape, _device, $"{layerId}.linear_grad_w", requiresGrad: false);

                // Собираем полный X на всех GPU
                VirtualBuffer fullX = AllGatherColumns(x.DataBuffer, totalRows, k, $"{layerId}.bwd_gather_x");

                if (batch == 1)
                {
                    // Оптимизация: если Batch == 1, пишем результат сразу в gradW без промежуточного буфера
                    _device.Dispatch(
                        bmmKernel,
                        buffers: new[] { fullX, gradOutput.DataBuffer, gradW.DataBuffer, bias.DataBuffer },
                        getWorkGroups: devIdx =>
                        {
                            uint shardN = (uint)(w.DataBuffer.ShardElementCounts[devIdx] / k);
                            return ((shardN + TS - 1) / TS, (k + TS - 1) / TS, 1);
                        },
                        getPushConstants: (devIdx, ptr) =>
                        {
                            uint shardN = (uint)(w.DataBuffer.ShardElementCounts[devIdx] / k);
                            *(BmmPushConstants*)ptr = new BmmPushConstants
                            {
                                M = k,
                                K = m,
                                N = shardN,
                                BatchStrideA = 0,
                                BatchStrideB = 0,
                                BatchStrideC = 0,
                                TransA = 1, // X^T
                                TransB = 0,
                                HasBias = 0
                            };
                        },
                        pushConstantSize: (uint)sizeof(BmmPushConstants)
                    );
                }
                else
                {
                    // Если Batch > 1: считаем [Batch, K, shardN], затем суммируем по батчу
                    var batchGradW = _device.CreateFloatBuffer($"{layerId}.batch_grad_w", (long)batch * k * n, MemoryAccess.DeviceOnly);

                    _device.Dispatch(
                        bmmKernel,
                        buffers: new[] { fullX, gradOutput.DataBuffer, batchGradW, bias.DataBuffer },
                        getWorkGroups: devIdx =>
                        {
                            uint shardN = (uint)(w.DataBuffer.ShardElementCounts[devIdx] / k);
                            return ((shardN + TS - 1) / TS, (k + TS - 1) / TS, batch);
                        },
                        getPushConstants: (devIdx, ptr) =>
                        {
                            uint shardN = (uint)(w.DataBuffer.ShardElementCounts[devIdx] / k);
                            *(BmmPushConstants*)ptr = new BmmPushConstants
                            {
                                M = k,
                                K = m,
                                N = shardN,
                                BatchStrideA = m * k,
                                BatchStrideB = m * shardN,
                                BatchStrideC = k * shardN,
                                TransA = 1,
                                TransB = 0,
                                HasBias = 0
                            };
                        },
                        pushConstantSize: (uint)sizeof(BmmPushConstants)
                    );

                    // Суммируем батчи локально на каждом GPU (интерпретируем как матрицу [batch, k * shardN])
                    ReduceColumnsSum(batchGradW, gradW.DataBuffer, batch);
                }
            }

            // ------------------------------------------------------------------------
            // 3. gradBias = Sum_BatchAndM(gradOutput) — полностью локально на каждом GPU!
            // ------------------------------------------------------------------------
            if (bias.RequiresGrad)
            {
                gradBias = new Tensor(bias.Shape, _device, $"{layerId}.linear_grad_bias", requiresGrad: false);
                ReduceColumnsSum(gradOutput.DataBuffer, gradBias.DataBuffer, totalRows);
            }

            return (gradX, gradW, gradBias);
        }


        #endregion
        #region MSE
        // В классе NnVkGlob:
        [StructLayout(LayoutKind.Sequential)]
        private struct MsePushConstants
        {
            public uint ShardCount;
            public uint TotalElements;
        }
        public unsafe Tensor MseLoss(Tensor pred, Tensor target, string layerId = "mse")
        {
            if (pred.Size != target.Size)
                throw new ArgumentException("Размеры pred и target не совпадают.");

            var diffBuf = _device.CreateFloatBuffer($"{layerId}_sq_diff", pred.Size, MemoryAccess.DeviceOnly);
            const uint localSize = 256;

            _device.Dispatch(
                _kernels["mse_partial_sq_diff"],
                buffers: new[] { pred.DataBuffer, target.DataBuffer, diffBuf },
                getWorkGroups: devIdx => (((uint)pred.DataBuffer.ShardElementCounts[devIdx] + localSize - 1) / localSize, 1, 1),
                getPushConstants: (devIdx, ptr) =>
                {
                    *(MsePushConstants*)ptr = new MsePushConstants
                    {
                        ShardCount = (uint)pred.DataBuffer.ShardElementCounts[devIdx],
                        TotalElements = (uint)pred.Size
                    };
                },
                pushConstantSize: 8
            );

            // Скачиваем массив квадратов ошибок и считаем среднее
            float[] sqDiffs = new float[pred.Size];
            fixed (float* pSq = sqDiffs)
            {
                _device.DownloadBuffer(diffBuf, (IntPtr)pSq, pred.Size * sizeof(float));
            }

            double sum = 0;
            for (int i = 0; i < sqDiffs.Length; i++) sum += sqDiffs[i];
            float meanLoss = (float)(sum / pred.Size);

            var lossTensor = new Tensor(new float[] { meanLoss }, new[] { 1 }, _device, $"{layerId}_loss", requiresGrad: pred.RequiresGrad);
            if (lossTensor.RequiresGrad)
            {
                lossTensor.Creator = new MseLossOp(pred, target, lossTensor, this, layerId);
            }

            return lossTensor;
        }

        public unsafe Tensor MseLossBackward(Tensor pred, Tensor target, string layerId = "mse_bwd")
        {
            var gradPred = new Tensor(pred.Shape, _device, $"{layerId}_grad_pred", requiresGrad: false);
            const uint localSize = 256;

            _device.Dispatch(
                _kernels["mse_backward"],
                buffers: new[] { pred.DataBuffer, target.DataBuffer, gradPred.DataBuffer },
                getWorkGroups: devIdx => (((uint)pred.DataBuffer.ShardElementCounts[devIdx] + localSize - 1) / localSize, 1, 1),
                getPushConstants: (devIdx, ptr) =>
                {
                    *(MsePushConstants*)ptr = new MsePushConstants
                    {
                        ShardCount = (uint)pred.DataBuffer.ShardElementCounts[devIdx],
                        TotalElements = (uint)pred.Size
                    };
                },
                pushConstantSize: 8
            );

            return gradPred;
        }
        #endregion
        [StructLayout(LayoutKind.Sequential)]
        private struct AdamWPushConstants
        {
            public uint ShardCount;
            public float Lr;
            public float Beta1;
            public float Beta2;
            public float Eps;
            public float WeightDecay;
            public float BiasCorr1;
            public float BiasCorr2;
        }

        public unsafe void AdamWStep(
            Tensor param,
            VirtualBuffer mBuffer,
            VirtualBuffer vBuffer,
            float lr,
            float beta1,
            float beta2,
            float eps,
            float weightDecay,
            int step)
        {
            if (param.Grad == null) return;

            float biasCorr1 = 1.0f - MathF.Pow(beta1, step);
            float biasCorr2 = 1.0f - MathF.Pow(beta2, step);

            var kernel = _kernels["adamw_step"];
            const uint localSize = 256;

            _device.Dispatch(
                kernel,
                buffers: new[] { param.DataBuffer, param.Grad.DataBuffer, mBuffer, vBuffer },
                getWorkGroups: devIdx =>
                {
                    uint shardCount = (uint)param.DataBuffer.ShardElementCounts[devIdx];
                    uint groupsX = (shardCount + localSize - 1) / localSize;
                    return (groupsX, 1, 1);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    *(AdamWPushConstants*)ptr = new AdamWPushConstants
                    {
                        ShardCount = (uint)param.DataBuffer.ShardElementCounts[devIdx],
                        Lr = lr,
                        Beta1 = beta1,
                        Beta2 = beta2,
                        Eps = eps,
                        WeightDecay = weightDecay,
                        BiasCorr1 = biasCorr1,
                        BiasCorr2 = biasCorr2
                    };
                },
                pushConstantSize: (uint)sizeof(AdamWPushConstants)
            );
        }
   

        [StructLayout(LayoutKind.Sequential)]
        private struct RopePushConstants
        {
            public uint TotalPairs;
            public uint SeqLen;
            public uint HalfHeadDim;
            public uint PosOffset;
            public float ThetaBase;
            public uint IsBackward;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct PermutePushConstants
        {
            public uint TotalElements;
            public uint Rank;
        }

        public unsafe Tensor Permute(Tensor x, int[] dims, int shardedAxis = -1, string layerId = "permute")
        {
            int rank = x.Shape.Length;
            if (dims.Length != rank || rank < 2)
                throw new ArgumentException($"Permute требует совпадения длины dims ({dims.Length}) и ранга тензора ({rank} >= 2).");

            int[] newShape = new int[rank];
            for (int i = 0; i < rank; i++) newShape[i] = x.Shape[dims[i]];

            int actualSrcShardAxis = shardedAxis == -1 ? rank - 1 : shardedAxis;
            int newShardAxis = Array.IndexOf(dims, actualSrcShardAxis);

            var y = new Tensor(newShape, _device, $"{layerId}_y", requiresGrad: x.RequiresGrad);

            Array.Copy(x.DataBuffer.ShardElementCounts, y.DataBuffer.ShardElementCounts, _device.DeviceCount);
            Array.Copy(x.DataBuffer.ShardSizesBytes, y.DataBuffer.ShardSizesBytes, _device.DeviceCount);

            // Создаём буфер метаданных: по (rank * 2) uint на каждое устройство
            long elemsPerDevice = rank * 2;
            var metaBuf = _device.CreateUniverseBuffer($"{layerId}_meta", elemsPerDevice * _device.DeviceCount, sizeof(uint), MemoryAccess.HostVisible);

            // Обратная перестановка: invPerm[srcAxis] = dstAxis
            int[] invPerm = new int[rank];
            for (int outAxis = 0; outAxis < rank; outAxis++)
                invPerm[dims[outAxis]] = outAxis;

            uint[] allMetaData = new uint[elemsPerDevice * _device.DeviceCount];

            for (int devIdx = 0; devIdx < _device.DeviceCount; devIdx++)
            {
                metaBuf.ShardElementCounts[devIdx] = elemsPerDevice;
                metaBuf.ShardSizesBytes[devIdx] = elemsPerDevice * sizeof(uint);

                uint[] localInShape = new uint[rank];
                uint[] localOutShape = new uint[rank];

                int globalShardDim = x.Shape[actualSrcShardAxis];
                long otherDimsProduct = x.Size / globalShardDim;
                int localShardDim = (int)(x.DataBuffer.ShardElementCounts[devIdx] / otherDimsProduct);

                for (int i = 0; i < rank; i++)
                    localInShape[i] = (uint)(i == actualSrcShardAxis ? localShardDim : x.Shape[i]);

                for (int i = 0; i < rank; i++)
                    localOutShape[i] = localInShape[dims[i]];

                uint[] outStrides = new uint[rank];
                uint curStride = 1;
                for (int i = rank - 1; i >= 0; i--)
                {
                    outStrides[i] = curStride;
                    curStride *= localOutShape[i];
                }

                long baseOffset = devIdx * elemsPerDevice;
                for (int d = 0; d < rank; d++)
                {
                    allMetaData[baseOffset + d] = localInShape[d];
                    allMetaData[baseOffset + rank + d] = outStrides[invPerm[d]];
                }
            }

            fixed (uint* pAllMeta = allMetaData)
                _device.UploadBuffer(metaBuf, (IntPtr)pAllMeta, allMetaData.Length * sizeof(uint));


            var kernel = _kernels["tensor_permute"];
            const uint localSize = 256;

            _device.Dispatch(
                kernel,
                buffers: new[] { x.DataBuffer, y.DataBuffer, metaBuf },
                getWorkGroups: devIdx =>
                {
                    uint elems = (uint)x.DataBuffer.ShardElementCounts[devIdx];
                    return ((elems + localSize - 1) / localSize, 1, 1);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    *(PermutePushConstants*)ptr = new PermutePushConstants
                    {
                        TotalElements = (uint)x.DataBuffer.ShardElementCounts[devIdx],
                        Rank = (uint)rank
                    };
                },
                pushConstantSize: (uint)sizeof(PermutePushConstants));

            if (y.RequiresGrad)
            {
                y.Creator = new PermuteOp(x, y, dims, actualSrcShardAxis, newShardAxis, this, layerId);
            }

            return y;
        }


        /// <summary>
        /// Применяет Rotary Positional Embeddings (RoPE) к тензору формы [Batch, Heads, SeqLen, HeadDim].
        /// </summary>
        public unsafe Tensor ApplyRoPE(
            Tensor x,
            uint posOffset = 0,
            float thetaBase = 10000.0f,
            bool isBackward = false,
            string layerId = "rope")
        {
            if (x.Shape.Length != 4)
                throw new ArgumentException("RoPE ожидает 4D тензор формы [Batch, Heads, SeqLen, HeadDim].");

            uint seqLen = (uint)x.Shape[0];
            uint headDim = (uint)x.Shape[1];
            if (headDim % 2 != 0)
                throw new ArgumentException("HeadDim для RoPE должен быть четным.");

            var y = new Tensor(x.Shape, _device, $"{layerId}_{(isBackward ? "bwd" : "fwd")}", requiresGrad: !isBackward && x.RequiresGrad);
            Array.Copy(x.DataBuffer.ShardElementCounts, y.DataBuffer.ShardElementCounts, _device.DeviceCount);
            Array.Copy(x.DataBuffer.ShardSizesBytes, y.DataBuffer.ShardSizesBytes, _device.DeviceCount);

            var kernel = _kernels["rope_apply"];
            const uint localSize = 256;

            _device.Dispatch(
                kernel,
                buffers: new[] { x.DataBuffer, y.DataBuffer },
                getWorkGroups: devIdx =>
                {
                    uint pairs = (uint)(x.DataBuffer.ShardElementCounts[devIdx] / 2);
                    return ((pairs + localSize - 1) / localSize, 1, 1);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    *(RopePushConstants*)ptr = new RopePushConstants
                    {
                        TotalPairs = (uint)(x.DataBuffer.ShardElementCounts[devIdx] / 2),
                        SeqLen = seqLen,
                        HalfHeadDim = headDim / 2,
                        PosOffset = posOffset,
                        ThetaBase = thetaBase,
                        IsBackward = isBackward ? 1u : 0u
                    };
                },
                pushConstantSize: (uint)sizeof(RopePushConstants)
            );

            if (y.RequiresGrad)
            {
                y.Creator = new RopeOp(x, y, posOffset, thetaBase, this, layerId);
            }

            return y;
        }
        #region FlashAttention
        [StructLayout(LayoutKind.Sequential)]


        private struct FlashAttnFwdPushConstants
        {
            public uint BatchHeads;
            public uint ShardQHeads;
            public uint NumGroups;
            public uint QSeqLen;
            public uint KvSeqLen;
            public uint KvStrideSeq;
            public uint HeadDim;
            public float Scale;
            public uint IsCausal;
            public uint PosOffset;
            public float SoftCap;
        }



        [StructLayout(LayoutKind.Sequential)]
        private struct FlashAttnBwdPushConstants
        {
            public uint BatchHeads;
            public uint SeqLen;
            public uint HeadDim;
            public float Scale;
            public uint IsCausal;
            public uint Mode;
        }

        public unsafe Tensor FlashAttention(
            Tensor q,
            Tensor k,
            Tensor v,
            bool isCausal = true,
            VirtualBuffer? kvCacheK = null,
            VirtualBuffer? kvCacheV = null,
            uint posOffset = 0,
            uint maxCacheSeqLen = 0,
            float softCap = 0.0f,
            string layerId = "flash_attn")
        {
            uint batch = (uint)q.Shape.First();
            uint totalQHeads = (uint)q.Shape.Skip(1).First();
            uint totalKvHeads = (uint)k.Shape.Skip(1).First();
            uint qSeqLen = (uint)q.Shape.Skip(2).First();
            uint headDim = (uint)q.Shape.Last();
            float scale = 1.0f / MathF.Sqrt(headDim);

            uint numGroups = totalQHeads / totalKvHeads;

            bool useCache = kvCacheK != null && kvCacheV != null;
            uint kvSeqLen = useCache ? (posOffset + qSeqLen) : qSeqLen;
            uint kvStrideSeq = useCache ? maxCacheSeqLen : qSeqLen;

            VirtualBuffer activeK = useCache ? kvCacheK! : k.DataBuffer;
            VirtualBuffer activeV = useCache ? kvCacheV! : v.DataBuffer;

            bool reqGrad = !useCache && (q.RequiresGrad || k.RequiresGrad || v.RequiresGrad);
            var output = new Tensor(q.Shape, _device, $"{layerId}_out", requiresGrad: reqGrad);

            // Сохраняем распределение шардов по головам Q
            Array.Copy(q.DataBuffer.ShardElementCounts, output.DataBuffer.ShardElementCounts, _device.DeviceCount);
            Array.Copy(q.DataBuffer.ShardSizesBytes, output.DataBuffer.ShardSizesBytes, _device.DeviceCount);

            // Буфер LogSumExp формы [Batch, TotalQHeads, QSeqLen]
            var logSumExpBuf = _device.CreateUniverseBuffer(
                $"{layerId}_lse",
                (long)batch * totalQHeads * qSeqLen,
                sizeof(float),
                MemoryAccess.DeviceOnly);

            for (int i = 0; i < _device.DeviceCount; i++)
            {
                long shardHeads = q.DataBuffer.ShardElementCounts[i] / ((long)batch * qSeqLen * headDim);
                logSumExpBuf.ShardElementCounts[i] = batch * shardHeads * qSeqLen;
                logSumExpBuf.ShardSizesBytes[i] = logSumExpBuf.ShardElementCounts[i] * sizeof(float);
            }

            const uint TS = 16;
            uint gridX = (qSeqLen + TS - 1) / TS;

            _device.Dispatch(
                _kernels["flash_attention_fwd"],
                buffers: new[] { q.DataBuffer, activeK, activeV, output.DataBuffer, logSumExpBuf },
                getWorkGroups: devIdx =>
                {
                    uint shardBatchHeads = (uint)(q.DataBuffer.ShardElementCounts[devIdx] / (qSeqLen * headDim));
                    return (gridX, shardBatchHeads, 1);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    uint shardQHeads = (uint)(q.DataBuffer.ShardElementCounts[devIdx] / (batch * qSeqLen * headDim));
                    uint shardBatchHeads = batch * shardQHeads;

                    *(FlashAttnFwdPushConstants*)ptr = new FlashAttnFwdPushConstants
                    {
                        BatchHeads = shardBatchHeads,
                        ShardQHeads = shardQHeads,
                        NumGroups = numGroups,
                        QSeqLen = qSeqLen,
                        KvSeqLen = kvSeqLen,
                        KvStrideSeq = kvStrideSeq,
                        HeadDim = headDim,
                        Scale = scale,
                        IsCausal = isCausal ? 1u : 0u,
                        PosOffset = posOffset,
                        SoftCap = softCap
                    };
                },
                pushConstantSize: (uint)sizeof(FlashAttnFwdPushConstants)
            );

            if (reqGrad)
            {
                output.Creator = new FlashAttentionOp(q, k, v, output, logSumExpBuf, isCausal, this, layerId);
            }

            return output;
        }



        public unsafe (Tensor dQ, Tensor dK, Tensor dV) FlashAttentionBackward(
            Tensor gradOutput,
            Tensor q,
            Tensor k,
            Tensor v,
            Tensor output,
            VirtualBuffer logSumExpBuf,
            bool isCausal,
            string layerId)
        {
            uint batch = (uint)q.Shape[0];
            uint totalHeads = (uint)q.Shape[1];
            uint seqLen = (uint)q.Shape[2];
            uint headDim = (uint)q.Shape[3];
            float scale = 1.0f / MathF.Sqrt(headDim);

            var dQ = new Tensor(q.Shape, _device, $"{layerId}_dq", requiresGrad: false);
            var dK = new Tensor(k.Shape, _device, $"{layerId}_dk", requiresGrad: false);
            var dV = new Tensor(v.Shape, _device, $"{layerId}_dv", requiresGrad: false);

            Array.Copy(q.DataBuffer.ShardElementCounts, dQ.DataBuffer.ShardElementCounts, _device.DeviceCount);
            Array.Copy(q.DataBuffer.ShardSizesBytes, dQ.DataBuffer.ShardSizesBytes, _device.DeviceCount);
            Array.Copy(k.DataBuffer.ShardElementCounts, dK.DataBuffer.ShardElementCounts, _device.DeviceCount);
            Array.Copy(k.DataBuffer.ShardSizesBytes, dK.DataBuffer.ShardSizesBytes, _device.DeviceCount);
            Array.Copy(v.DataBuffer.ShardElementCounts, dV.DataBuffer.ShardElementCounts, _device.DeviceCount);
            Array.Copy(v.DataBuffer.ShardSizesBytes, dV.DataBuffer.ShardSizesBytes, _device.DeviceCount);

            var dBuf = _device.CreateUniverseBuffer($"{layerId}_d_vec", (long)batch * totalHeads * seqLen, sizeof(float), MemoryAccess.DeviceOnly);
            Array.Copy(logSumExpBuf.ShardElementCounts, dBuf.ShardElementCounts, _device.DeviceCount);
            Array.Copy(logSumExpBuf.ShardSizesBytes, dBuf.ShardSizesBytes, _device.DeviceCount);

            var kernel = _kernels["flash_attention_bwd"];
            var buffers = new[] { q.DataBuffer, k.DataBuffer, v.DataBuffer, output.DataBuffer, gradOutput.DataBuffer, logSumExpBuf, dBuf, dQ.DataBuffer, dK.DataBuffer, dV.DataBuffer };

            const uint TS = 16;
            uint gridX = (seqLen + TS - 1) / TS;

            // Запускаем 3 фазы (Mode 1: D, Mode 2: dQ, Mode 3: dK & dV)
            for (uint mode = 1; mode <= 3; mode++)
            {
                uint currentMode = mode;
                _device.Dispatch(
                    kernel,
                    buffers: buffers,
                    getWorkGroups: devIdx =>
                    {
                        uint shardBatchHeads = (uint)(q.DataBuffer.ShardElementCounts[devIdx] / (seqLen * headDim));
                        return (gridX, shardBatchHeads, 1);
                    },
                    getPushConstants: (devIdx, ptr) =>
                    {
                        uint shardBatchHeads = (uint)(q.DataBuffer.ShardElementCounts[devIdx] / (seqLen * headDim));
                        *(FlashAttnBwdPushConstants*)ptr = new FlashAttnBwdPushConstants
                        {
                            BatchHeads = shardBatchHeads,
                            SeqLen = seqLen,
                            HeadDim = headDim,
                            Scale = scale,
                            IsCausal = isCausal ? 1u : 0u,
                            Mode = currentMode
                        };
                    },
                    pushConstantSize: (uint)sizeof(FlashAttnBwdPushConstants)
                );
            }

            return (dQ, dK, dV);
        }

        #endregion
        [StructLayout(LayoutKind.Sequential)]
        private struct BinaryOpPushConstants
        {
            public uint ShardCount;
            public uint OpType;
        }

        public unsafe Tensor Add(Tensor a, Tensor b, string opId = "add")
        {
            if (a.Size != b.Size) throw new ArgumentException("Размеры тензоров для Add не совпадают.");

            bool reqGrad = a.RequiresGrad || b.RequiresGrad;
            var y = new Tensor(a.Shape, _device, $"{opId}_y", requiresGrad: reqGrad);
            Array.Copy(a.DataBuffer.ShardElementCounts, y.DataBuffer.ShardElementCounts, _device.DeviceCount);
            Array.Copy(a.DataBuffer.ShardSizesBytes, y.DataBuffer.ShardSizesBytes, _device.DeviceCount);

            const uint localSize = 256;
            _device.Dispatch(
                _kernels["binary_forward"],
                buffers: new[] { a.DataBuffer, b.DataBuffer, y.DataBuffer },
                getWorkGroups: devIdx => (((uint)a.DataBuffer.ShardElementCounts[devIdx] + localSize - 1) / localSize, 1, 1),
                getPushConstants: (devIdx, ptr) =>
                {
                    *(BinaryOpPushConstants*)ptr = new BinaryOpPushConstants
                    {
                        ShardCount = (uint)a.DataBuffer.ShardElementCounts[devIdx],
                        OpType = 0
                    };
                },
                pushConstantSize: 8
            );

            if (reqGrad) y.Creator = new AddOp(a, b, y, this);
            return y;
        }

        public unsafe Tensor Mul(Tensor a, Tensor b, string opId = "mul")
        {
            if (a.Size != b.Size) throw new ArgumentException("Размеры тензоров для Mul не совпадают.");

            bool reqGrad = a.RequiresGrad || b.RequiresGrad;
            var y = new Tensor(a.Shape, _device, $"{opId}_y", requiresGrad: reqGrad);
            Array.Copy(a.DataBuffer.ShardElementCounts, y.DataBuffer.ShardElementCounts, _device.DeviceCount);
            Array.Copy(a.DataBuffer.ShardSizesBytes, y.DataBuffer.ShardSizesBytes, _device.DeviceCount);

            const uint localSize = 256;
            _device.Dispatch(
                _kernels["binary_forward"],
                buffers: new[] { a.DataBuffer, b.DataBuffer, y.DataBuffer },
                getWorkGroups: devIdx => (((uint)a.DataBuffer.ShardElementCounts[devIdx] + localSize - 1) / localSize, 1, 1),
                getPushConstants: (devIdx, ptr) =>
                {
                    *(BinaryOpPushConstants*)ptr = new BinaryOpPushConstants
                    {
                        ShardCount = (uint)a.DataBuffer.ShardElementCounts[devIdx],
                        OpType = 1
                    };
                },
                pushConstantSize: 8
            );

            if (reqGrad) y.Creator = new MulOp(a, b, y, this, opId);
            return y;
        }

        public unsafe (Tensor gradA, Tensor gradB) MulBackward(Tensor a, Tensor b, Tensor gradOut, string opId)
        {
            var gradA = new Tensor(a.Shape, _device, $"{opId}_grad_a", requiresGrad: false);
            var gradB = new Tensor(b.Shape, _device, $"{opId}_grad_b", requiresGrad: false);

            Array.Copy(a.DataBuffer.ShardElementCounts, gradA.DataBuffer.ShardElementCounts, _device.DeviceCount);
            Array.Copy(a.DataBuffer.ShardSizesBytes, gradA.DataBuffer.ShardSizesBytes, _device.DeviceCount);
            Array.Copy(b.DataBuffer.ShardElementCounts, gradB.DataBuffer.ShardElementCounts, _device.DeviceCount);
            Array.Copy(b.DataBuffer.ShardSizesBytes, gradB.DataBuffer.ShardSizesBytes, _device.DeviceCount);

            const uint localSize = 256;
            _device.Dispatch(
                _kernels["binary_mul_backward"],
                buffers: new[] { a.DataBuffer, b.DataBuffer, gradOut.DataBuffer, gradA.DataBuffer, gradB.DataBuffer },
                getWorkGroups: devIdx => (((uint)a.DataBuffer.ShardElementCounts[devIdx] + localSize - 1) / localSize, 1, 1),
                getPushConstants: (devIdx, ptr) =>
                {
                    *(BinaryOpPushConstants*)ptr = new BinaryOpPushConstants
                    {
                        ShardCount = (uint)a.DataBuffer.ShardElementCounts[devIdx],
                        OpType = 1
                    };
                },
                pushConstantSize: 8
            );

            return (gradA, gradB);
        }
        [StructLayout(LayoutKind.Sequential)]
        private struct EmbeddingPushConstants
        {
            public uint TotalTokens;
            public uint ShardDModel;
            public uint VocabSize;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct CrossEntropyPushConstants
        {
            public uint NumRows;
            public uint ShardVocab;
            public uint VocabOffset;
            public uint DeviceIndex;
            public uint DeviceCount;
            public uint ValidCount;
            public uint Mode;
        }

        public unsafe Tensor EmbeddingForward(int[] tokenIds, int[] batchSeqShape, Tensor weightTable, string layerId = "emb")
        {
            uint totalTokens = (uint)tokenIds.Length;
            uint vocabSize = (uint)weightTable.Shape.First();
            uint dModel = (uint)weightTable.Shape.Last();

            // Копируем индексы токенов полностью на каждый GPU
            var tokenBuf = _device.CreateUniverseBuffer($"{layerId}_tokens", totalTokens * _device.DeviceCount, sizeof(int), MemoryAccess.DeviceOnly);
            for (int i = 0; i < _device.DeviceCount; i++)
            {
                tokenBuf.ShardElementCounts[i] = totalTokens;
                tokenBuf.ShardSizesBytes[i] = totalTokens * sizeof(int);
            }

            fixed (int* pTokens = tokenIds)
            {
                int[] replicatedTokens = new int[totalTokens * _device.DeviceCount];
                for (int i = 0; i < _device.DeviceCount; i++)
                    Array.Copy(tokenIds, 0, replicatedTokens, i * (int)totalTokens, (int)totalTokens);

                fixed (int* pRep = replicatedTokens)
                    _device.UploadBuffer(tokenBuf, (IntPtr)pRep, (long)replicatedTokens.Length * sizeof(int));
            }

            int[] outShape = new int[batchSeqShape.Length + 1];
            Array.Copy(batchSeqShape, outShape, batchSeqShape.Length);
            outShape[^1] = (int)dModel;

            var y = new Tensor(outShape, _device, $"{layerId}_out", requiresGrad: weightTable.RequiresGrad);
            const uint localSize = 256;

            _device.Dispatch(
                _kernels["embedding_forward"],
                buffers: new[] { tokenBuf, weightTable.DataBuffer, y.DataBuffer },
                getWorkGroups: devIdx => (((uint)y.DataBuffer.ShardElementCounts[devIdx] + localSize - 1) / localSize, 1, 1),
                getPushConstants: (devIdx, ptr) =>
                {
                    *(EmbeddingPushConstants*)ptr = new EmbeddingPushConstants
                    {
                        TotalTokens = totalTokens,
                        ShardDModel = (uint)(weightTable.DataBuffer.ShardElementCounts[devIdx] / vocabSize),
                        VocabSize = vocabSize
                    };
                },
                pushConstantSize: 12
            );

            if (y.RequiresGrad)
            {
                y.Creator = new EmbeddingOp(tokenBuf, weightTable, y, totalTokens, this, layerId);
            }

            return y;
        }

        public unsafe Tensor EmbeddingBackward(VirtualBuffer tokenBuf, Tensor weightTable, Tensor gradOutput, uint totalTokens, string layerId)
        {
            uint vocabSize = (uint)weightTable.Shape.First();
            var gradWeight = new Tensor(weightTable.Shape, _device, $"{layerId}_grad_w", requiresGrad: false);
            _device.FillZero(gradWeight.DataBuffer);

            const uint localSize = 256;

            _device.Dispatch(
                _kernels["embedding_backward"],
                buffers: new[] { tokenBuf, gradOutput.DataBuffer, gradWeight.DataBuffer },
                getWorkGroups: devIdx =>
                {
                    uint shardDModel = (uint)(weightTable.DataBuffer.ShardElementCounts[devIdx] / vocabSize);
                    return ((shardDModel + localSize - 1) / localSize, 1, 1);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    *(EmbeddingPushConstants*)ptr = new EmbeddingPushConstants
                    {
                        TotalTokens = totalTokens,
                        ShardDModel = (uint)(weightTable.DataBuffer.ShardElementCounts[devIdx] / vocabSize),
                        VocabSize = vocabSize
                    };
                },
                pushConstantSize: 12
            );

            return gradWeight;
        }

        public unsafe Tensor CrossEntropyLoss(Tensor logits, int[] targetIds, int padId = -1,
    int gradAccumSteps = 1,int batch_size=1, string layerId = "ce")
        {
            uint vocabSize = (uint)logits.Shape.Last();
            uint numRows = (uint)(logits.Size / vocabSize);
            if (targetIds.Length != numRows)
                throw new ArgumentException($"Длина targetIds ({targetIds.Length}) не совпадает с числом токенов ({numRows}).");

            uint validCount = (uint)targetIds.Count(id => id >= 0);
            int[] maskedTargets = new int[numRows];
            uint rawValidCount = 0;
            for (int i = 0; i < numRows; i++)
            {
                if (targetIds[i] == padId || targetIds[i] < 0)
                {
                    maskedTargets[i] = -1;
                }
                else
                {
                    maskedTargets[i] = targetIds[i];
                    rawValidCount++;
                }
            }

            // Делим градиент на gradAccumSteps прямо через знаменатель ValidCount
            uint effectiveValidCount = rawValidCount * (uint)Math.Max(1, gradAccumSteps);
            // Реплицируем targetIds на все GPU
            var targetBuf = _device.CreateUniverseBuffer($"{layerId}_targets", numRows * _device.DeviceCount, sizeof(int), MemoryAccess.DeviceOnly);
            int[] repTargets = new int[numRows * _device.DeviceCount];
            for (int i = 0; i < _device.DeviceCount; i++)
            {
                targetBuf.ShardElementCounts[i] = numRows;
                targetBuf.ShardSizesBytes[i] = numRows * sizeof(int);
                Array.Copy(maskedTargets, 0, repTargets, i * (int)numRows, (int)numRows);
            }
            fixed (int* pTargets = repTargets)
                _device.UploadBuffer(targetBuf, (IntPtr)pTargets, (long)repTargets.Length * sizeof(int));

            // Выходные буферы для потерь по строкам и предвычисленного градиента dLogits
            var rowLossesBuf = _device.CreateUniverseBuffer($"{layerId}_row_losses", numRows * _device.DeviceCount, sizeof(float), MemoryAccess.DeviceOnly);
            for (int i = 0; i < _device.DeviceCount; i++)
            {
                rowLossesBuf.ShardElementCounts[i] = numRows;
                rowLossesBuf.ShardSizesBytes[i] = numRows * sizeof(float);
            }

            var gradLogits = new Tensor(logits.Shape, _device, $"{layerId}_dlogits", requiresGrad: false);

            // Вычисляем смещения словаря на каждом GPU
            uint[] shardVocabs = new uint[_device.DeviceCount];
            uint[] vocabOffsets = new uint[_device.DeviceCount];
            uint curOffset = 0;
            for (int i = 0; i < _device.DeviceCount; i++)
            {
                shardVocabs[i] = (uint)(logits.DataBuffer.ShardElementCounts[i] / numRows);
                vocabOffsets[i] = curOffset;
                curOffset += shardVocabs[i];
            }

            long sharedBytes = (long)numRows * _device.DeviceCount * 3 * sizeof(float);
            var sharedComm = _device.GetOrCreateSharedBuffer("global_tp_reduction_scratchpad", sharedBytes);
            var kernel = _kernels["cross_entropy_tp"];

            // Stage 1 + Stage 2
            for (uint mode = 1; mode <= 2; mode++)
            {
                uint curMode = mode;
                _device.DispatchWithShared(
                    kernel,
                    deviceBuffers: new[] { logits.DataBuffer, targetBuf, rowLossesBuf, gradLogits.DataBuffer },
                    sharedBuffer: sharedComm,
                    getWorkGroups: _ => (numRows, 1, 1),
                    getPushConstants: (devIdx, ptr) =>
                    {
                        *(CrossEntropyPushConstants*)ptr = new CrossEntropyPushConstants
                        {
                            NumRows = numRows,
                            ShardVocab = shardVocabs[devIdx],
                            VocabOffset = vocabOffsets[devIdx],
                            DeviceIndex = (uint)devIdx,
                            DeviceCount = (uint)_device.DeviceCount,
                            ValidCount = effectiveValidCount,
                            Mode = curMode
                        };
                    },
                    pushConstantSize: (uint)sizeof(CrossEntropyPushConstants)
                );
            }

            // Скачиваем rowLosses с первого GPU (на всех картах они идентичны) и усредняем по validCount
            float[] losses = new float[numRows];
            fixed (float* pLosses = losses)
                _device.DownloadBuffer(rowLossesBuf, (IntPtr)pLosses, numRows * sizeof(float));

            double totalLoss = 0;
            for (int i = 0; i < losses.Length; i++) totalLoss += losses[i];
            float meanLoss = validCount > 0 ? (float)(totalLoss / ((float)rawValidCount/batch_size)) : 0.0f;

            var lossTensor = new Tensor(new float[] { meanLoss }, new[] { 1 }, _device, $"{layerId}_loss", requiresGrad: logits.RequiresGrad);
            if (lossTensor.RequiresGrad)
            {
                lossTensor.Creator = new CrossEntropyOp(logits, gradLogits, lossTensor, this);
            }

            return lossTensor;
        }
        #region rmkv
        [StructLayout(LayoutKind.Sequential)]
        private struct TokenShiftPushConstants
        {
            public uint Batch;
            public uint SeqLen;
            public uint ShardDim;
            public uint HasPrevState;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct Wkv5PushConstants
        {
            public uint Batch;
            public uint SeqLen;
            public uint ShardHeads;
            public uint HeadDim;
            public uint UseState;
        }

        // ============================================================================
        // RWKV TOKEN SHIFT (FORWARD & BACKWARD)
        // ============================================================================

        public unsafe Tensor TokenShift(Tensor x, Tensor mu, VirtualBuffer? prevStateX = null, string layerId = "ts")
        {
            uint batch = (uint)x.Shape.First();
            uint seqLen = (uint)x.Shape.Skip(1).First();
            uint dModel = (uint)x.Shape.Last();

            bool reqGrad = x.RequiresGrad || mu.RequiresGrad;
            var y = new Tensor(x.Shape, _device, $"{layerId}_out", requiresGrad: reqGrad);

            // Если prevStateX не передан (обучение), передаём x.DataBuffer как фиктивный дескриптор
            VirtualBuffer stateDescriptor = prevStateX ?? x.DataBuffer;
            const uint localSize = 256;

            _device.Dispatch(
                _kernels["token_shift_forward"],
                buffers: new[] { x.DataBuffer, mu.DataBuffer, stateDescriptor, y.DataBuffer },
                getWorkGroups: devIdx =>
                {
                    uint elems = (uint)x.DataBuffer.ShardElementCounts[devIdx];
                    return ((elems + localSize - 1) / localSize, 1, 1);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    uint shardDim = (uint)(x.DataBuffer.ShardElementCounts[devIdx] / (batch * seqLen));
                    *(TokenShiftPushConstants*)ptr = new TokenShiftPushConstants
                    {
                        Batch = batch,
                        SeqLen = seqLen,
                        ShardDim = shardDim,
                        HasPrevState = prevStateX != null ? 1u : 0u
                    };
                },
                pushConstantSize: (uint)sizeof(TokenShiftPushConstants)
            );

            if (reqGrad)
            {
                y.Creator = new TokenShiftOp(x, mu, y, this, layerId);
            }

            return y;
        }

        public unsafe (Tensor gradX, Tensor gradMu) TokenShiftBackward(Tensor gradOut, Tensor x, Tensor mu, string layerId)
        {
            uint batch = (uint)x.Shape.First();
            uint seqLen = (uint)x.Shape.Skip(1).First();
            uint totalRows = batch * seqLen;

            var gradX = new Tensor(x.Shape, _device, $"{layerId}_grad_x", requiresGrad: false);
            var gradMu = new Tensor(mu.Shape, _device, $"{layerId}_grad_mu", requiresGrad: false);

            // Временный буфер для накопления вклада каждого токена в gradMu: [Batch * SeqLen, ShardDim]
            var gradMuPart = _device.CreateFloatBuffer($"{layerId}_grad_mu_part", x.Size, MemoryAccess.DeviceOnly);
            const uint localSize = 256;

            _device.Dispatch(
                _kernels["token_shift_backward"],
                buffers: new[] { x.DataBuffer, mu.DataBuffer, gradOut.DataBuffer, gradX.DataBuffer, gradMuPart },
                getWorkGroups: devIdx =>
                {
                    uint elems = (uint)x.DataBuffer.ShardElementCounts[devIdx];
                    return ((elems + localSize - 1) / localSize, 1, 1);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    uint shardDim = (uint)(x.DataBuffer.ShardElementCounts[devIdx] / totalRows);
                    *(TokenShiftPushConstants*)ptr = new TokenShiftPushConstants
                    {
                        Batch = batch,
                        SeqLen = seqLen,
                        ShardDim = shardDim,
                        HasPrevState = 0
                    };
                },
                pushConstantSize: (uint)sizeof(TokenShiftPushConstants)
            );

            // Суммируем gradMuPart по всем батчам и шагам времени -> gradMu (локально на каждом GPU)
            ReduceColumnsSum(gradMuPart, gradMu.DataBuffer, totalRows);

            return (gradX, gradMu);
        }

        // ============================================================================
        // RWKV-5 WKV RECURRENT MATRIX ATTENTION (FORWARD & BACKWARD)
        // ============================================================================

        public unsafe Tensor Wkv5Forward(
            Tensor r,
            Tensor k,
            Tensor v,
            Tensor wDecay,
            Tensor uBonus,
            VirtualBuffer? stateBuf = null,
            string layerId = "wkv5")
        {
            uint batch = (uint)r.Shape.First();
            uint seqLen = (uint)r.Shape.Skip(1).First();
            uint totalHeads = (uint)r.Shape.Skip(2).First();
            uint headDim = (uint)r.Shape.Last();

            bool reqGrad = r.RequiresGrad || k.RequiresGrad || v.RequiresGrad || wDecay.RequiresGrad || uBonus.RequiresGrad;
            var y = new Tensor(r.Shape, _device, $"{layerId}_out", requiresGrad: reqGrad);

            // Сохраняем распределение шардов по головам
            Array.Copy(r.DataBuffer.ShardElementCounts, y.DataBuffer.ShardElementCounts, _device.DeviceCount);
            Array.Copy(r.DataBuffer.ShardSizesBytes, y.DataBuffer.ShardSizesBytes, _device.DeviceCount);

            // Если stateBuf не передан (режим обучения), создаём временный скретчпад или передаём wDecay как заглушку
            VirtualBuffer activeStateBuf = stateBuf ?? wDecay.DataBuffer;

            _device.Dispatch(
                _kernels["wkv5_forward"],
                buffers: new[] { r.DataBuffer, k.DataBuffer, v.DataBuffer, wDecay.DataBuffer, uBonus.DataBuffer, activeStateBuf, y.DataBuffer },
                getWorkGroups: devIdx =>
                {
                    uint shardHeads = (uint)(r.DataBuffer.ShardElementCounts[devIdx] / (batch * seqLen * headDim));
                    return (1u, shardHeads, batch); // 1 группа по X (64 потока >= headDim), shardHeads по Y, batch по Z
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    uint shardHeads = (uint)(r.DataBuffer.ShardElementCounts[devIdx] / (batch * seqLen * headDim));
                    *(Wkv5PushConstants*)ptr = new Wkv5PushConstants
                    {
                        Batch = batch,
                        SeqLen = seqLen,
                        ShardHeads = shardHeads,
                        HeadDim = headDim,
                        UseState = stateBuf != null ? 1u : 0u
                    };
                },
                pushConstantSize: (uint)sizeof(Wkv5PushConstants)
            );

            if (reqGrad)
            {
                y.Creator = new Wkv5Op(r, k, v, wDecay, uBonus, y, this, layerId);
            }

            return y;
        }

        public unsafe (Tensor dR, Tensor dK, Tensor dV, Tensor dW, Tensor dU) Wkv5Backward(
            Tensor gradOut,
            Tensor r,
            Tensor k,
            Tensor v,
            Tensor wDecay,
            Tensor uBonus,
            string layerId)
        {
            uint batch = (uint)r.Shape.First();
            uint seqLen = (uint)r.Shape.Skip(1).First();
            uint totalHeads = (uint)r.Shape.Skip(2).First();
            uint headDim = (uint)r.Shape.Last();

            var dR = new Tensor(r.Shape, _device, $"{layerId}_dr", requiresGrad: false);
            var dK = new Tensor(k.Shape, _device, $"{layerId}_dk", requiresGrad: false);
            var dV = new Tensor(v.Shape, _device, $"{layerId}_dv", requiresGrad: false);
            var dW = new Tensor(wDecay.Shape, _device, $"{layerId}_dw", requiresGrad: false);
            var dU = new Tensor(uBonus.Shape, _device, $"{layerId}_du", requiresGrad: false);

            // Копируем метаданные шардирования по головам
            Array.Copy(r.DataBuffer.ShardElementCounts, dR.DataBuffer.ShardElementCounts, _device.DeviceCount);
            Array.Copy(r.DataBuffer.ShardSizesBytes, dR.DataBuffer.ShardSizesBytes, _device.DeviceCount);
            Array.Copy(r.DataBuffer.ShardElementCounts, dK.DataBuffer.ShardElementCounts, _device.DeviceCount);
            Array.Copy(r.DataBuffer.ShardSizesBytes, dK.DataBuffer.ShardSizesBytes, _device.DeviceCount);
            Array.Copy(r.DataBuffer.ShardElementCounts, dV.DataBuffer.ShardElementCounts, _device.DeviceCount);
            Array.Copy(r.DataBuffer.ShardSizesBytes, dV.DataBuffer.ShardSizesBytes, _device.DeviceCount);

            // Буферы под dW и dU по батчам: [Batch, TotalHeads, HeadDim] (всегда FP32)
            VirtualBuffer dWTarget = batch == 1
                ? dW.DataBuffer
                : _device.CreateUniverseBuffer($"{layerId}_dw_part", (long)batch * totalHeads * headDim, sizeof(float), MemoryAccess.DeviceOnly);

            VirtualBuffer dUTarget = batch == 1
                ? dU.DataBuffer
                : _device.CreateUniverseBuffer($"{layerId}_du_part", (long)batch * totalHeads * headDim, sizeof(float), MemoryAccess.DeviceOnly);

            if (batch > 1)
            {
                for (int i = 0; i < _device.DeviceCount; i++)
                {
                    dWTarget.ShardElementCounts[i] = wDecay.DataBuffer.ShardElementCounts[i] * batch;
                    dWTarget.ShardSizesBytes[i] = dWTarget.ShardElementCounts[i] * sizeof(float);
                    dUTarget.ShardElementCounts[i] = uBonus.DataBuffer.ShardElementCounts[i] * batch;
                    dUTarget.ShardSizesBytes[i] = dUTarget.ShardElementCounts[i] * sizeof(float);
                }
            }

            _device.Dispatch(
                _kernels["wkv5_backward"],
                buffers: new[] { r.DataBuffer, k.DataBuffer, v.DataBuffer, wDecay.DataBuffer, uBonus.DataBuffer, gradOut.DataBuffer, dR.DataBuffer, dK.DataBuffer, dV.DataBuffer, dWTarget, dUTarget },
                getWorkGroups: devIdx =>
                {
                    uint shardHeads = (uint)(r.DataBuffer.ShardElementCounts[devIdx] / (batch * seqLen * headDim));
                    return (1u, shardHeads, batch);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    uint shardHeads = (uint)(r.DataBuffer.ShardElementCounts[devIdx] / (batch * seqLen * headDim));
                    *(Wkv5PushConstants*)ptr = new Wkv5PushConstants
                    {
                        Batch = batch,
                        SeqLen = seqLen,
                        ShardHeads = shardHeads,
                        HeadDim = headDim,
                        UseState = 0
                    };
                },
                pushConstantSize: (uint)sizeof(Wkv5PushConstants)
            );

            // Если Batch > 1, суммируем батчи локально на каждом GPU
            if (batch > 1)
            {
                ReduceColumnsSum(dWTarget, dW.DataBuffer, batch);
                ReduceColumnsSum(dUTarget, dU.DataBuffer, batch);
            }

            return (dR, dK, dV, dW, dU);
        }



        // И добавьте метод в NnVkGlob:
        public unsafe void SaveTokenShiftState(Tensor x, VirtualBuffer prevStateX)
        {
            uint batch = (uint)x.Shape.First();
            uint seqLen = (uint)x.Shape.Skip(1).First();
            const uint localSize = 256;

            _device.Dispatch(
                _kernels["token_shift_save_last"],
                buffers: new[] { x.DataBuffer, prevStateX },
                getWorkGroups: devIdx =>
                {
                    uint elems = (uint)prevStateX.ShardElementCounts[devIdx];
                    return ((elems + localSize - 1) / localSize, 1, 1);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    uint shardDim = (uint)(prevStateX.ShardElementCounts[devIdx] / batch);
                    *(TokenShiftPushConstants*)ptr = new TokenShiftPushConstants
                    {
                        Batch = batch,
                        SeqLen = seqLen,
                        ShardDim = shardDim,
                        HasPrevState = 1
                    };
                },
                pushConstantSize: (uint)sizeof(TokenShiftPushConstants)
            );
        }

        #endregion
        #region KV_CHACHE
        [StructLayout(LayoutKind.Sequential)]
        private struct KvCacheWritePushConstants
        {
            public uint ShardHeads;
            public uint NewSeqLen;
            public uint MaxSeqLen;
            public uint HeadDim;
            public uint PosOffset;
        }

        /// <summary>
        /// Записывает новые ключи (newK) и значения (newV) формы [1, ShardHeads, NewSeqLen, HeadDim]
        /// в соответствующие шарды буферов кэша начиная с позиции posOffset.
        /// </summary>
        public unsafe void WriteKvCache(
            Tensor newK,
            Tensor newV,
            VirtualBuffer cacheK,
            VirtualBuffer cacheV,
            uint posOffset,
            uint maxSeqLen)
        {
            uint newSeqLen = (uint)newK.Shape.Skip(2).First();
            uint headDim = (uint)newK.Shape.Last();

            var kernel = _kernels["kv_cache_write"];
            const uint localSize = 256;

            _device.Dispatch(
                kernel,
                buffers: new[] { newK.DataBuffer, newV.DataBuffer, cacheK, cacheV },
                getWorkGroups: devIdx =>
                {
                    uint elems = (uint)newK.DataBuffer.ShardElementCounts[devIdx];
                    return ((elems + localSize - 1) / localSize, 1, 1);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    uint shardHeads = (uint)(newK.DataBuffer.ShardElementCounts[devIdx] / (newSeqLen * headDim));
                    *(KvCacheWritePushConstants*)ptr = new KvCacheWritePushConstants
                    {
                        ShardHeads = shardHeads,
                        NewSeqLen = newSeqLen,
                        MaxSeqLen = maxSeqLen,
                        HeadDim = headDim,
                        PosOffset = posOffset
                    };
                },
                pushConstantSize: (uint)sizeof(KvCacheWritePushConstants)
            );
        }

        #endregion
        #region ScaledEmmbeding
        [StructLayout(LayoutKind.Sequential)]
        private struct ScaledEmbeddingPushConstants
        {
            public uint TotalTokens;
            public uint ShardDModel;
            public uint VocabSize;
            public float Scale;
        }

        public unsafe Tensor ScaledEmbeddingForward(int[] tokenIds, int[] batchSeqShape, Tensor weightTable, float scale, string layerId = "scaled_emb")
        {
            uint totalTokens = (uint)tokenIds.Length;
            uint vocabSize = (uint)weightTable.Shape.First();
            uint dModel = (uint)weightTable.Shape.Last();

            var tokenBuf = _device.CreateUniverseBuffer($"{layerId}_tokens", totalTokens * _device.DeviceCount, sizeof(int), MemoryAccess.DeviceOnly);
            int[] replicatedTokens = new int[totalTokens * _device.DeviceCount];
            for (int i = 0; i < _device.DeviceCount; i++)
            {
                tokenBuf.ShardElementCounts[i] = totalTokens;
                tokenBuf.ShardSizesBytes[i] = totalTokens * sizeof(int);
                Array.Copy(tokenIds, 0, replicatedTokens, i * (int)totalTokens, (int)totalTokens);
            }
            fixed (int* pRep = replicatedTokens)
                _device.UploadBuffer(tokenBuf, (IntPtr)pRep, (long)replicatedTokens.Length * sizeof(int));

            int[] outShape = new int[batchSeqShape.Length + 1];
            Array.Copy(batchSeqShape, outShape, batchSeqShape.Length);
            outShape[^1] = (int)dModel;

            var y = new Tensor(outShape, _device, $"{layerId}_out", requiresGrad: weightTable.RequiresGrad);
            const uint localSize = 256;

            _device.Dispatch(
                _kernels["scaled_embedding_forward"],
                buffers: new[] { tokenBuf, weightTable.DataBuffer, y.DataBuffer },
                getWorkGroups: devIdx => (((uint)y.DataBuffer.ShardElementCounts[devIdx] + localSize - 1) / localSize, 1, 1),
                getPushConstants: (devIdx, ptr) =>
                {
                    *(ScaledEmbeddingPushConstants*)ptr = new ScaledEmbeddingPushConstants
                    {
                        TotalTokens = totalTokens,
                        ShardDModel = (uint)(weightTable.DataBuffer.ShardElementCounts[devIdx] / vocabSize),
                        VocabSize = vocabSize,
                        Scale = scale
                    };
                },
                pushConstantSize: 16
            );

            if (y.RequiresGrad)
            {
                y.Creator = new ScaledEmbeddingOp(tokenBuf, weightTable, y, totalTokens, scale, this, layerId);
            }

            return y;
        }

        public unsafe Tensor ScaledEmbeddingBackward(VirtualBuffer tokenBuf, Tensor weightTable, Tensor gradOutput, uint totalTokens, float scale, string layerId)
        {
            uint vocabSize = (uint)weightTable.Shape.First();
            var gradWeight = new Tensor(weightTable.Shape, _device, $"{layerId}_grad_w", requiresGrad: false);
            _device.FillZero(gradWeight.DataBuffer);
            const uint localSize = 256;

            _device.Dispatch(
                _kernels["scaled_embedding_backward"],
                buffers: new[] { tokenBuf, gradOutput.DataBuffer, gradWeight.DataBuffer },
                getWorkGroups: devIdx =>
                {
                    uint shardDModel = (uint)(weightTable.DataBuffer.ShardElementCounts[devIdx] / vocabSize);
                    return ((shardDModel + localSize - 1) / localSize, 1, 1);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    *(ScaledEmbeddingPushConstants*)ptr = new ScaledEmbeddingPushConstants
                    {
                        TotalTokens = totalTokens,
                        ShardDModel = (uint)(weightTable.DataBuffer.ShardElementCounts[devIdx] / vocabSize),
                        VocabSize = vocabSize,
                        Scale = scale
                    };
                },
                pushConstantSize: 16
            );

            return gradWeight;
        }
        #endregion
        #region TiedLinear
        [StructLayout(LayoutKind.Sequential)]
        private struct SoftCapPushConstants
        {
            public uint ShardCount;
            public float Cap;
        }

        public unsafe Tensor LogitSoftCap(Tensor x, float cap = 30.0f, string layerId = "softcap")
        {
            if (cap <= 0.0f) return x;

            var y = new Tensor(x.Shape, _device, $"{layerId}_y", requiresGrad: x.RequiresGrad);
            const uint localSize = 256;

            _device.Dispatch(
                _kernels["softcap_forward"],
                buffers: new[] { x.DataBuffer, y.DataBuffer },
                getWorkGroups: devIdx => (((uint)x.DataBuffer.ShardElementCounts[devIdx] + localSize - 1) / localSize, 1, 1),
                getPushConstants: (devIdx, ptr) =>
                {
                    *(SoftCapPushConstants*)ptr = new SoftCapPushConstants
                    {
                        ShardCount = (uint)x.DataBuffer.ShardElementCounts[devIdx],
                        Cap = cap
                    };
                },
                pushConstantSize: 8
            );

            if (y.RequiresGrad)
            {
                y.Creator = new SoftCapOp(x, y, cap, this, layerId);
            }

            return y;
        }

        public unsafe Tensor LogitSoftCapBackward(Tensor x, Tensor gradOut, float cap, string layerId)
        {
            var gradIn = new Tensor(x.Shape, _device, $"{layerId}_grad_in", requiresGrad: false);
            const uint localSize = 256;

            _device.Dispatch(
                _kernels["softcap_backward"],
                buffers: new[] { x.DataBuffer, gradOut.DataBuffer, gradIn.DataBuffer },
                getWorkGroups: devIdx => (((uint)x.DataBuffer.ShardElementCounts[devIdx] + localSize - 1) / localSize, 1, 1),
                getPushConstants: (devIdx, ptr) =>
                {
                    *(SoftCapPushConstants*)ptr = new SoftCapPushConstants
                    {
                        ShardCount = (uint)x.DataBuffer.ShardElementCounts[devIdx],
                        Cap = cap
                    };
                },
                pushConstantSize: 8
            );

            return gradIn;
        }

        /// <summary>
        /// Умножает x [Batch, M, DModel] на транспонированную таблицу эмбеддингов embWeight [VocabSize, DModel]^T
        /// без создания отдельной матрицы весов выходного слоя.
        /// </summary>
        /// <summary>
        /// Умножает x [Batch, M, DModel] на транспонированную таблицу эмбеддингов embWeight [VocabSize, DModel]^T
        /// без создания отдельной матрицы весов выходного слоя.
        /// </summary>
        public unsafe Tensor TiedLinearForward(Tensor x, Tensor embWeight, string layerId = "tied_lm_head")
        {
            uint batch = (uint)x.Shape.First();
            uint m = (uint)x.Shape.Skip(1).First();
            uint dModel = (uint)x.Shape.Last();
            uint vocabSize = (uint)embWeight.Shape.First();
            uint totalRows = batch * m;

            bool reqGrad = x.RequiresGrad || embWeight.RequiresGrad;
            var y = new Tensor(new[] { (int)batch, (int)m, (int)vocabSize }, _device, $"{layerId}_logits", requiresGrad: reqGrad);

            // Временный буфер полной формы [Batch, M, VocabSize] на каждом GPU под частичные суммы
            long fullElemsPerGpu = (long)batch * m * vocabSize;
            int elemBytes = _device.DefaultDataType == DataType.Float16 ? 2 : 4;
            var partialLogits = _device.CreateUniverseBuffer($"{layerId}.partial_logits", fullElemsPerGpu * _device.DeviceCount, elemBytes, MemoryAccess.DeviceOnly);

            var bmmKernel = _kernels["bmm_permute_tiled"];
            const uint TS = 16;

            // 1. Каждый GPU умножает свой шард x [M, shardD] на свой шард embWeight^T [shardD, VocabSize]
            _device.Dispatch(
                bmmKernel,
                buffers: new[] { x.DataBuffer, embWeight.DataBuffer, partialLogits, x.DataBuffer }, // bias не используется
                getWorkGroups: _ => ((vocabSize + TS - 1) / TS, (m + TS - 1) / TS, batch),
                getPushConstants: (devIdx, ptr) =>
                {
                    uint shardD = (uint)(embWeight.DataBuffer.ShardElementCounts[devIdx] / vocabSize);
                    *(BmmPushConstants*)ptr = new BmmPushConstants
                    {
                        M = m,
                        K = shardD,
                        N = vocabSize,
                        BatchStrideA = m * shardD,
                        BatchStrideB = 0,
                        BatchStrideC = m * vocabSize,
                        TransA = 0,
                        TransB = 1, // Транспонируем embWeight на лету!
                        HasBias = 0
                    };
                },
                pushConstantSize: (uint)sizeof(BmmPushConstants)
            );
            //if (_device.DeviceCount > 1)
            {
                // 2. Суммируем вклады со всех GPU и раскладываем по столбцам VocabSize
                AllReduceScatterColumns(partialLogits, y.DataBuffer, totalRows, vocabSize);
            }
            if (reqGrad)
            {
                y.Creator = new TiedLinearOp(x, embWeight, y, this, layerId);
            }

            return y;
        }

        public unsafe (Tensor? gradX, Tensor? gradEmbWeight) TiedLinearBackward(
            Tensor gradOutput,
            Tensor x,
            Tensor embWeight,
            string layerId)
        {
            uint batch = (uint)x.Shape.First();
            uint m = (uint)x.Shape.Skip(1).First();
            uint dModel = (uint)x.Shape.Last();
            uint vocabSize = (uint)embWeight.Shape.First();
            uint totalRows = batch * m;

            Tensor? gradX = null;
            Tensor? gradEmbWeight = null;

            // Собираем полный gradOutput [Batch * M, VocabSize] на всех GPU
            VirtualBuffer fullGradOut = AllGatherColumns(gradOutput.DataBuffer, totalRows, vocabSize, $"{layerId}.bwd_gather_dout");

            var bmmKernel = _kernels["bmm_permute_tiled"];
            const uint TS = 16;

            // 1. gradX = fullGradOut [M, VocabSize] * embWeight [VocabSize, shardD] -> сразу в нужный шард!
            if (x.RequiresGrad)
            {
                gradX = new Tensor(x.Shape, _device, $"{layerId}_grad_x", requiresGrad: false);

                _device.Dispatch(
                    bmmKernel,
                    buffers: new[] { fullGradOut, embWeight.DataBuffer, gradX.DataBuffer, x.DataBuffer },
                    getWorkGroups: devIdx =>
                    {
                        uint shardD = (uint)(embWeight.DataBuffer.ShardElementCounts[devIdx] / vocabSize);
                        return ((shardD + TS - 1) / TS, (m + TS - 1) / TS, batch);
                    },
                    getPushConstants: (devIdx, ptr) =>
                    {
                        uint shardD = (uint)(embWeight.DataBuffer.ShardElementCounts[devIdx] / vocabSize);
                        *(BmmPushConstants*)ptr = new BmmPushConstants
                        {
                            M = m,
                            K = vocabSize,
                            N = shardD,
                            BatchStrideA = m * vocabSize,
                            BatchStrideB = 0,
                            BatchStrideC = m * shardD,
                            TransA = 0,
                            TransB = 0,
                            HasBias = 0
                        };
                    },
                    pushConstantSize: (uint)sizeof(BmmPushConstants)
                );
            }

            // 2. gradEmbWeight = Sum_Batch(fullGradOut^T [VocabSize, M] * x [M, shardD])
            if (embWeight.RequiresGrad)
            {
                gradEmbWeight = new Tensor(embWeight.Shape, _device, $"{layerId}_grad_emb_w", requiresGrad: false);

                VirtualBuffer targetBuf = batch == 1
                    ? gradEmbWeight.DataBuffer
                    : _device.CreateFloatBuffer($"{layerId}_batch_grad_emb", (long)batch * vocabSize * dModel, MemoryAccess.DeviceOnly);

                _device.Dispatch(
                    bmmKernel,
                    buffers: new[] { fullGradOut, x.DataBuffer, targetBuf, x.DataBuffer },
                    getWorkGroups: devIdx =>
                    {
                        uint shardD = (uint)(embWeight.DataBuffer.ShardElementCounts[devIdx] / vocabSize);
                        return ((shardD + TS - 1) / TS, (vocabSize + TS - 1) / TS, batch);
                    },
                    getPushConstants: (devIdx, ptr) =>
                    {
                        uint shardD = (uint)(embWeight.DataBuffer.ShardElementCounts[devIdx] / vocabSize);
                        *(BmmPushConstants*)ptr = new BmmPushConstants
                        {
                            M = vocabSize,
                            K = m,
                            N = shardD,
                            BatchStrideA = m * vocabSize,
                            BatchStrideB = m * shardD,
                            BatchStrideC = vocabSize * shardD,
                            TransA = 1,
                            TransB = 0,
                            HasBias = 0
                        };
                    },
                    pushConstantSize: (uint)sizeof(BmmPushConstants)
                );

                if (batch > 1)
                {
                    ReduceColumnsSum(targetBuf, gradEmbWeight.DataBuffer, batch);
                }
            }

            return (gradX, gradEmbWeight);
        }


        #endregion
        #region LinearMemory
        [StructLayout(LayoutKind.Sequential)]
        private struct LinearMemoryPushConstants
        {
            public uint Batch;
            public uint SeqLen;
            public uint ShardDim;
            public uint DState;
            public uint HasPrevState;
        }

        public unsafe Tensor LinearMemoryForward(
            Tensor x,
            Tensor gatesFull,
            Tensor readerC,
            VirtualBuffer stateBuf,
            uint dState,
            bool hasPrevState,
            string layerId = "ssm")
        {
            uint batch = (uint)x.Shape[0];
            uint seqLen = (uint)x.Shape[1];
            bool reqGrad = x.RequiresGrad || gatesFull.RequiresGrad || readerC.RequiresGrad;

            var y = new Tensor(x.Shape, _device, $"{layerId}_out", requiresGrad: reqGrad);
            Array.Copy(x.DataBuffer.ShardElementCounts, y.DataBuffer.ShardElementCounts, _device.DeviceCount);
            Array.Copy(x.DataBuffer.ShardSizesBytes, y.DataBuffer.ShardSizesBytes, _device.DeviceCount);

            // Если идет обучение и передано начальное состояние, сохраняем его копию для Backward
            // Если идет обучение и передано начальное состояние, сохраняем его копию для Backward
            VirtualBuffer? initialStateCopy = null;
            if (reqGrad && hasPrevState)
            {
                long totalStateElements = stateBuf.TotalSizeBytes / sizeof(float);
                initialStateCopy = _device.CreateUniverseBuffer(
                    $"{layerId}_init_state", totalStateElements, sizeof(float), MemoryAccess.DeviceOnly);

                for (int i = 0; i < _device.DeviceCount; i++)
                {
                    initialStateCopy.ShardElementCounts[i] = stateBuf.ShardElementCounts[i];
                    initialStateCopy.ShardSizesBytes[i] = stateBuf.ShardSizesBytes[i];
                }

                _device.CopyBuffer(stateBuf, initialStateCopy);
            }


            // Буфер истории состояний [Batch, SeqLen, TotalDModel, DState] (FP32)
            var stateHistory = _device.CreateUniverseBuffer(
                $"{layerId}_state_hist", x.Size * dState, sizeof(float), MemoryAccess.DeviceOnly);
            int dtypeSize = Device.DefaultDataType == DataType.Float16 ? 2 : 4;
            for (int i = 0; i < _device.DeviceCount; i++)
            {
                stateHistory.ShardElementCounts[i] = x.DataBuffer.ShardElementCounts[i] * dState;
                stateHistory.ShardSizesBytes[i] = stateHistory.ShardElementCounts[i] * dtypeSize;
            }

            // Заглушка для неиспользуемых слотов 6..9
            var dummy = x.DataBuffer;
            var buffers = new[] {
        x.DataBuffer, gatesFull.DataBuffer, readerC.DataBuffer, stateBuf, y.DataBuffer, stateHistory,
        dummy, dummy, dummy, dummy
    };

            const uint localSize = 256;

            // Этап 1: Параллельное сканирование состояния по (Batch * ShardDim * DState)
            _device.Dispatch(
                _kernels["ssm_state_scan"],
                buffers: buffers,
                getWorkGroups: devIdx =>
                {
                    uint shardDim = (uint)(x.DataBuffer.ShardElementCounts[devIdx] / (batch * seqLen));
                    uint totalElems = batch * shardDim * dState;
                    return ((totalElems + localSize - 1) / localSize, 1, 1);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    uint shardDim = (uint)(x.DataBuffer.ShardElementCounts[devIdx] / (batch * seqLen));
                    *(LinearMemoryPushConstants*)ptr = new LinearMemoryPushConstants
                    {
                        Batch = batch,
                        SeqLen = seqLen,
                        ShardDim = shardDim,
                        DState = dState,
                        HasPrevState = hasPrevState ? 1u : 0u
                    };
                },
                pushConstantSize: 20);

            // Этап 2: Вычисление выхода y = sum_s(StateHistory) * ReaderC
            _device.Dispatch(
                _kernels["ssm_readout_fwd"],
                buffers: buffers,
                getWorkGroups: devIdx =>
                {
                    uint elems = (uint)x.DataBuffer.ShardElementCounts[devIdx];
                    return ((elems + localSize - 1) / localSize, 1, 1);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    uint shardDim = (uint)(x.DataBuffer.ShardElementCounts[devIdx] / (batch * seqLen));
                    *(LinearMemoryPushConstants*)ptr = new LinearMemoryPushConstants
                    {
                        Batch = batch,
                        SeqLen = seqLen,
                        ShardDim = shardDim,
                        DState = dState,
                        HasPrevState = hasPrevState ? 1u : 0u
                    };
                },
                pushConstantSize: 20);

            if (reqGrad)
            {
                y.Creator = new LinearMemoryOp(
                    x, gatesFull, readerC, y, initialStateCopy ?? stateBuf, stateHistory, dState, hasPrevState, this, layerId);
            }

            return y;
        }

        public unsafe (Tensor gradX, Tensor gradGatesFull, Tensor gradReader) LinearMemoryBackward(
            Tensor gradOutput,
            Tensor x,
            Tensor gatesFull,
            Tensor readerC,
            VirtualBuffer initialStateBuf,
            VirtualBuffer stateHistory,
            uint dState,
            bool hasPrevState,
            string layerId)
        {
            uint batch = (uint)x.Shape[0];
            uint seqLen = (uint)x.Shape[1];
            uint totalRows = batch * seqLen;
            uint gateCols = dState * 2;

            var gradX = new Tensor(x.Shape, _device, $"{layerId}_grad_x", requiresGrad: false);
            var gradReader = new Tensor(readerC.Shape, _device, $"{layerId}_grad_reader", requiresGrad: false);
            var gradGatesFull = new Tensor(gatesFull.Shape, _device, $"{layerId}_grad_gates", requiresGrad: false);

            Array.Copy(x.DataBuffer.ShardElementCounts, gradX.DataBuffer.ShardElementCounts, _device.DeviceCount);
            Array.Copy(x.DataBuffer.ShardSizesBytes, gradX.DataBuffer.ShardSizesBytes, _device.DeviceCount);
            Array.Copy(readerC.DataBuffer.ShardElementCounts, gradReader.DataBuffer.ShardElementCounts, _device.DeviceCount);
            Array.Copy(readerC.DataBuffer.ShardSizesBytes, gradReader.DataBuffer.ShardSizesBytes, _device.DeviceCount);

            // Временные шардированные буферы под частичные градиенты по DState и ShardDim
            var gradXPart = _device.CreateUniverseBuffer(
                $"{layerId}_grad_x_part", x.Size * dState, sizeof(float), MemoryAccess.DeviceOnly);
            var gradGatesPart = _device.CreateFloatBuffer($"{layerId}_grad_gates_part", x.Size * gateCols, MemoryAccess.DeviceOnly);

            for (int i = 0; i < _device.DeviceCount; i++)
            {
                long shardElems = x.DataBuffer.ShardElementCounts[i];
                gradXPart.ShardElementCounts[i] = shardElems * dState;
                gradXPart.ShardSizesBytes[i] = shardElems * dState * sizeof(float);

                gradGatesPart.ShardElementCounts[i] = shardElems * gateCols;
                gradGatesPart.ShardSizesBytes[i] = shardElems * gateCols * sizeof(float);
            }

            // Заметьте: в слот 4 (Out) передаем gradX.DataBuffer для записи в ssm_readout_bwd
            var buffers = new[] {
        x.DataBuffer, gatesFull.DataBuffer, readerC.DataBuffer, initialStateBuf, gradX.DataBuffer, stateHistory,
        gradOutput.DataBuffer, gradXPart, gradGatesPart, gradReader.DataBuffer
    };

            const uint localSize = 256;

            // Этап 1: Обратный проход во времени по каждому элементу (b, d, s)
            _device.Dispatch(
                _kernels["ssm_backward_scan"],
                buffers: buffers,
                getWorkGroups: devIdx =>
                {
                    uint shardDim = (uint)(x.DataBuffer.ShardElementCounts[devIdx] / totalRows);
                    uint totalElems = batch * shardDim * dState;
                    return ((totalElems + localSize - 1) / localSize, 1, 1);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    uint shardDim = (uint)(x.DataBuffer.ShardElementCounts[devIdx] / totalRows);
                    *(LinearMemoryPushConstants*)ptr = new LinearMemoryPushConstants
                    {
                        Batch = batch,
                        SeqLen = seqLen,
                        ShardDim = shardDim,
                        DState = dState,
                        HasPrevState = hasPrevState ? 1u : 0u
                    };
                },
                pushConstantSize: 20);

            // Этап 2: Собираем gradX (сумма по DState) и gradReader за один проход
            _device.Dispatch(
                _kernels["ssm_readout_bwd"],
                buffers: buffers,
                getWorkGroups: devIdx =>
                {
                    uint elems = (uint)x.DataBuffer.ShardElementCounts[devIdx];
                    return ((elems + localSize - 1) / localSize, 1, 1);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    uint shardDim = (uint)(x.DataBuffer.ShardElementCounts[devIdx] / totalRows);
                    *(LinearMemoryPushConstants*)ptr = new LinearMemoryPushConstants
                    {
                        Batch = batch,
                        SeqLen = seqLen,
                        ShardDim = shardDim,
                        DState = dState,
                        HasPrevState = hasPrevState ? 1u : 0u
                    };
                },
                pushConstantSize: 20);

            // Этап 3: Сворачиваем gradGatesPart [totalRows * ShardDim, 2 * DState] -> [totalRows, 2 * DState]
            // Если GPU = 1, используем ваш ReduceColumnsSum
            if (_device.DeviceCount == 1)
            {
                uint shardDim = (uint)(x.DataBuffer.ShardElementCounts[0] / totalRows);
                ReduceColumnsSum(gradGatesPart, gradGatesFull.DataBuffer, shardDim);
            }

            else
            {
                // Для Multi-GPU сначала сворачиваем локально по ShardDim, затем суммируем между картами через AllReduceScatterColumns
                // (или собираем полную копию, если Gates реплицированы)
                AllReduceScatterColumns(gradGatesPart, gradGatesFull.DataBuffer, totalRows, gateCols);
            }
            // Console.WriteLine($"gradOut={HostReturner.ToCpu(gradOutput).Max(MathF.Abs):E3}, gradX={HostReturner.ToCpu(gradX).Max(MathF.Abs):E3}, gradGates={HostReturner.ToCpu(gradGatesFull).Max(MathF.Abs):E3}");

            return (gradX, gradGatesFull, gradReader);
        }


        #endregion
        #region CasualConv1d
        [StructLayout(LayoutKind.Sequential)]
        private struct CausalConv1dPushConstants
        {
            public uint Batch;
            public uint SeqLen;
            public uint ShardDim;
            public uint KernelSize;
        }

        public unsafe Tensor CausalConv1dForward(Tensor x, Tensor weight, Tensor bias, string layerId = "conv1d")
        {
            uint batch = (uint)x.Shape[0];
            uint seqLen = (uint)x.Shape[1];
            uint kernelSize = (uint)weight.Shape[1];
            bool reqGrad = x.RequiresGrad || weight.RequiresGrad || bias.RequiresGrad;

            var y = new Tensor(x.Shape, _device, $"{layerId}_out", requiresGrad: reqGrad);
            Array.Copy(x.DataBuffer.ShardElementCounts, y.DataBuffer.ShardElementCounts, _device.DeviceCount);
            Array.Copy(x.DataBuffer.ShardSizesBytes, y.DataBuffer.ShardSizesBytes, _device.DeviceCount);

            var dummy = x.DataBuffer;
            const uint localSize = 256;

            _device.Dispatch(
                _kernels["conv1d_forward"],
                buffers: new[] { x.DataBuffer, weight.DataBuffer, bias.DataBuffer, y.DataBuffer, dummy, dummy, dummy },
                getWorkGroups: devIdx =>
                {
                    uint elems = (uint)x.DataBuffer.ShardElementCounts[devIdx];
                    return ((elems + localSize - 1) / localSize, 1, 1);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    uint shardDim = (uint)(x.DataBuffer.ShardElementCounts[devIdx] / (batch * seqLen));
                    *(CausalConv1dPushConstants*)ptr = new CausalConv1dPushConstants
                    {
                        Batch = batch,
                        SeqLen = seqLen,
                        ShardDim = shardDim,
                        KernelSize = kernelSize
                    };
                },
                pushConstantSize: 16
            );

            if (reqGrad)
            {
                y.Creator = new CausalConv1dOp(x, weight, bias, y, this, layerId);
            }

            return y;
        }

        public unsafe (Tensor? gradX, Tensor? gradWeight, Tensor? gradBias) CausalConv1dBackward(
            Tensor gradOutput,
            Tensor x,
            Tensor weight,
            Tensor bias,
            string layerId)
        {
            uint batch = (uint)x.Shape[0];
            uint seqLen = (uint)x.Shape[1];
            uint totalRows = batch * seqLen;
            uint kernelSize = (uint)weight.Shape[1];

            Tensor? gradX = x.RequiresGrad
                ? new Tensor(x.Shape, _device, $"{layerId}_grad_x", requiresGrad: false)
                : null;
            Tensor? gradWeight = weight.RequiresGrad
                ? new Tensor(weight.Shape, _device, $"{layerId}_grad_w", requiresGrad: false)
                : null;
            Tensor? gradBias = bias.RequiresGrad
                ? new Tensor(bias.Shape, _device, $"{layerId}_grad_b", requiresGrad: false)
                : null;

            if (gradX != null)
            {
                Array.Copy(x.DataBuffer.ShardElementCounts, gradX.DataBuffer.ShardElementCounts, _device.DeviceCount);
                Array.Copy(x.DataBuffer.ShardSizesBytes, gradX.DataBuffer.ShardSizesBytes, _device.DeviceCount);
            }

            // Временный шардированный буфер под частичные градиенты весов: [Batch * SeqLen, ShardDim * KernelSize] (всегда FP32)
            int elemBytes = _device.DefaultDataType == DataType.Float16 ? sizeof(ushort) : sizeof(float);
            var gradWPart = _device.CreateFloatBuffer($"{layerId}_grad_w_part", x.Size * kernelSize, MemoryAccess.DeviceOnly);
            for (int i = 0; i < _device.DeviceCount; i++)
            {
                gradWPart.ShardElementCounts[i] = x.DataBuffer.ShardElementCounts[i] * kernelSize;
                gradWPart.ShardSizesBytes[i] = gradWPart.ShardElementCounts[i] * elemBytes;
            }

            var gradXBuf = gradX != null ? gradX.DataBuffer : x.DataBuffer;
            const uint localSize = 256;

            // 1. Считаем gradX и частичные вклады по токенам в gradWPart
            _device.Dispatch(
                _kernels["conv1d_backward"],
                buffers: new[] { x.DataBuffer, weight.DataBuffer, bias.DataBuffer, x.DataBuffer,
                         gradOutput.DataBuffer, gradXBuf, gradWPart },
                getWorkGroups: devIdx =>
                {
                    uint elems = (uint)x.DataBuffer.ShardElementCounts[devIdx];
                    return ((elems + localSize - 1) / localSize, 1, 1);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    uint shardDim = (uint)(x.DataBuffer.ShardElementCounts[devIdx] / totalRows);
                    *(CausalConv1dPushConstants*)ptr = new CausalConv1dPushConstants
                    {
                        Batch = batch,
                        SeqLen = seqLen,
                        ShardDim = shardDim,
                        KernelSize = kernelSize
                    };
                },
                pushConstantSize: 16
            );

            // 2. Суммируем gradWPart по всем строкам [Batch * SeqLen] -> gradWeight (локально на каждом GPU!)
            if (gradWeight != null)
            {
                ReduceColumnsSum(gradWPart, gradWeight.DataBuffer, totalRows);
            }

            // 3. Суммируем gradOutput по всем строкам [Batch * SeqLen] -> gradBias (локально на каждом GPU!)
            if (gradBias != null)
            {
                ReduceColumnsSum(gradOutput.DataBuffer, gradBias.DataBuffer, totalRows);
            }

            return (gradX, gradWeight, gradBias);
        }

        #endregion
        #region dropout
        [StructLayout(LayoutKind.Sequential)]
        private struct DropoutPushConstants
        {
            public uint ShardCount;
            public uint Seed;
            public float Prob;
            public float Scale;
        }

        private uint _dropoutStepCounter = 1;

        public unsafe Tensor Dropout(Tensor x, float prob = 0.1f, bool isTraining = true, string opId = "dropout")
        {
            // В режиме инференса или при prob == 0 возвращаем тензор без изменений (zero-cost)
            if (!isTraining || prob <= 0.0f) return x;
            if (prob >= 1.0f) throw new ArgumentException("Вероятность dropout должна быть < 1.0.");

            float scale = 1.0f / (1.0f - prob);
            uint baseSeed = unchecked((uint)(Environment.TickCount ^ (_dropoutStepCounter++ * 1664525u)));

            var y = new Tensor(x.Shape, _device, $"{opId}_y", requiresGrad: x.RequiresGrad);
            Array.Copy(x.DataBuffer.ShardElementCounts, y.DataBuffer.ShardElementCounts, _device.DeviceCount);
            Array.Copy(x.DataBuffer.ShardSizesBytes, y.DataBuffer.ShardSizesBytes, _device.DeviceCount);

            // Буфер маски [x.Size] (по uint на элемент; CreateIntBuffer уже есть в VirtualDevice)
            var maskBuf = _device.CreateIntBuffer($"{opId}_mask", x.Size, MemoryAccess.DeviceOnly);
            Array.Copy(x.DataBuffer.ShardElementCounts, maskBuf.ShardElementCounts, _device.DeviceCount);
            for (int i = 0; i < _device.DeviceCount; i++)
                maskBuf.ShardSizesBytes[i] = maskBuf.ShardElementCounts[i] * sizeof(uint);

            var dummy = x.DataBuffer;
            const uint localSize = 256;

            _device.Dispatch(
                _kernels["dropout_forward"],
                buffers: new[] { x.DataBuffer, y.DataBuffer, maskBuf, dummy, dummy },
                getWorkGroups: devIdx =>
                {
                    uint elems = (uint)x.DataBuffer.ShardElementCounts[devIdx];
                    return ((elems + localSize - 1) / localSize, 1, 1);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    *(DropoutPushConstants*)ptr = new DropoutPushConstants
                    {
                        ShardCount = (uint)x.DataBuffer.ShardElementCounts[devIdx],
                        Seed = unchecked(baseSeed + (uint)devIdx * 1013904223u),
                        Prob = prob,
                        Scale = scale
                    };
                },
                pushConstantSize: 16);

            if (y.RequiresGrad)
            {
                y.Creator = new DropoutOp(x, y, maskBuf, scale, this, opId);
            }

            return y;
        }

        public unsafe Tensor DropoutBackward(Tensor gradOutput, VirtualBuffer maskBuf, float scale, string opId)
        {
            var gradIn = new Tensor(gradOutput.Shape, _device, $"{opId}_grad_in", requiresGrad: false);
            Array.Copy(gradOutput.DataBuffer.ShardElementCounts, gradIn.DataBuffer.ShardElementCounts, _device.DeviceCount);
            Array.Copy(gradOutput.DataBuffer.ShardSizesBytes, gradIn.DataBuffer.ShardSizesBytes, _device.DeviceCount);

            var dummy = gradOutput.DataBuffer;
            const uint localSize = 256;

            _device.Dispatch(
                _kernels["dropout_backward"],
                buffers: new[] { dummy, dummy, maskBuf, gradOutput.DataBuffer, gradIn.DataBuffer },
                getWorkGroups: devIdx =>
                {
                    uint elems = (uint)gradOutput.DataBuffer.ShardElementCounts[devIdx];
                    return ((elems + localSize - 1) / localSize, 1, 1);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    *(DropoutPushConstants*)ptr = new DropoutPushConstants
                    {
                        ShardCount = (uint)gradOutput.DataBuffer.ShardElementCounts[devIdx],
                        Seed = 0,
                        Prob = 0.0f,
                        Scale = scale
                    };
                },
                pushConstantSize: 16);

            return gradIn;
        }

        #endregion
        #region NASoftmaxCrossEntropyLoss
        [StructLayout(LayoutKind.Sequential)]
        private struct NaCrossEntropyPushConstants
        {
            public uint NumRows;
            public uint ShardVocab;
            public uint VocabOffset;
            public uint DeviceIndex;
            public uint DeviceCount;
            public uint ValidCount;
            public uint Mode;
            public float Alpha;
            public float T;
        }

        public unsafe Tensor NASoftmaxCrossEntropyLoss(
            Tensor logits,
            int[] targetIds,
            float alpha = 1.2f,
            float k = 0.7f,
            int padId = 0,
            int gradAccumSteps = 1,
            float lossScale = 1.0f,
            int batch_size=1,
            string layerId = "na_ce")
        {
            if (alpha <= 1.0f)
                throw new ArgumentException("alpha должно быть больше 1.0.");

            uint vocabSize = (uint)logits.Shape.Last();
            uint numRows = (uint)(logits.Size / vocabSize);
            float T = vocabSize * k;

            if (targetIds.Length != numRows)
                throw new ArgumentException($"Длина targetIds ({targetIds.Length}) не совпадает с числом токенов ({numRows}).");

            int[] maskedTargets = new int[numRows];
            uint validCount = 0;
            for (int i = 0; i < numRows; i++)
            {
                if (targetIds[i] == padId || targetIds[i] < 0)
                {
                    maskedTargets[i] = -1;
                }
                else
                {
                    maskedTargets[i] = targetIds[i];
                    validCount++;
                }
            }

            // Умножаем градиент на lossScale за счёт деления знаменателя ValidCount на lossScale
            float denomScale = Math.Max(1, gradAccumSteps) / Math.Max(1e-6f, lossScale);
            uint effectiveValidCount = Math.Max(1u, (uint)MathF.Round(validCount * denomScale));

            // 1. Реплицируем maskedTargets на все GPU
            var targetBuf = _device.CreateUniverseBuffer(
                $"{layerId}_targets", numRows * _device.DeviceCount, sizeof(int), MemoryAccess.DeviceOnly);
            int[] repTargets = new int[numRows * _device.DeviceCount];
            for (int i = 0; i < _device.DeviceCount; i++)
            {
                targetBuf.ShardElementCounts[i] = numRows;
                targetBuf.ShardSizesBytes[i] = numRows * sizeof(int);
                Array.Copy(maskedTargets, 0, repTargets, i * (int)numRows, (int)numRows);
            }
            fixed (int* pTargets = repTargets)
                _device.UploadBuffer(targetBuf, (IntPtr)pTargets, (long)repTargets.Length * sizeof(int));

            // 2. ВАЖНО для FP16: probsBuf ВСЕГДА выделяем в float32 (sizeof(float)),
            // а в na_softmax_nll.slang объявляем RWStructuredBuffer<float> Probs;
            var probsBuf = _device.CreateUniverseBuffer(
                $"{layerId}_probs", logits.Size, sizeof(float), MemoryAccess.DeviceOnly);
            Array.Copy(logits.DataBuffer.ShardElementCounts, probsBuf.ShardElementCounts, _device.DeviceCount);
            for (int i = 0; i < _device.DeviceCount; i++)
                probsBuf.ShardSizesBytes[i] = probsBuf.ShardElementCounts[i] * sizeof(float);

            var rowLossesBuf = _device.CreateUniverseBuffer(
                $"{layerId}_row_losses", numRows * _device.DeviceCount, sizeof(float), MemoryAccess.DeviceOnly);
            for (int i = 0; i < _device.DeviceCount; i++)
            {
                rowLossesBuf.ShardElementCounts[i] = numRows;
                rowLossesBuf.ShardSizesBytes[i] = numRows * sizeof(float);
            }

            var gradLogits = new Tensor(logits.Shape, _device, $"{layerId}_dlogits", requiresGrad: false);
            Array.Copy(logits.DataBuffer.ShardElementCounts, gradLogits.DataBuffer.ShardElementCounts, _device.DeviceCount);
            Array.Copy(logits.DataBuffer.ShardSizesBytes, gradLogits.DataBuffer.ShardSizesBytes, _device.DeviceCount);

            // Смещения словаря на каждом GPU
            uint[] shardVocabs = new uint[_device.DeviceCount];
            uint[] vocabOffsets = new uint[_device.DeviceCount];
            uint curOffset = 0;
            for (int i = 0; i < _device.DeviceCount; i++)
            {
                shardVocabs[i] = (uint)(logits.DataBuffer.ShardElementCounts[i] / numRows);
                vocabOffsets[i] = curOffset;
                curOffset += shardVocabs[i];
            }

            // Общий межкартовый буфер [NumRows * DeviceCount * 4]
            long sharedBytes = (long)numRows * _device.DeviceCount * 4 * sizeof(float);
            var sharedComm = _device.GetOrCreateSharedBuffer("global_tp_reduction_scratchpad", sharedBytes);

            var buffers = new[] { logits.DataBuffer, probsBuf, targetBuf, rowLossesBuf, gradLogits.DataBuffer };

            // 3. Forward (4 стадии: max_x -> sum_u -> sum_z -> probs & loss)
            var fwdKernel = _kernels["na_ce_forward"];
            for (uint mode = 1; mode <= 4; mode++)
            {
                uint curMode = mode;
                _device.DispatchWithShared(
                    fwdKernel,
                    deviceBuffers: buffers,
                    sharedBuffer: sharedComm,
                    getWorkGroups: _ => (numRows, 1, 1),
                    getPushConstants: (devIdx, ptr) =>
                    {
                        *(NaCrossEntropyPushConstants*)ptr = new NaCrossEntropyPushConstants
                        {
                            NumRows = numRows,
                            ShardVocab = shardVocabs[devIdx],
                            VocabOffset = vocabOffsets[devIdx],
                            DeviceIndex = (uint)devIdx,
                            DeviceCount = (uint)_device.DeviceCount,
                            ValidCount = effectiveValidCount,
                            Mode = curMode,
                            Alpha = alpha,
                            T = T
                        };
                    },
                    pushConstantSize: 36);
            }

            // 4. Backward (3 стадии: предвычисляем gradLogits, если идет обучение)
            if (logits.RequiresGrad)
            {
                var bwdKernel = _kernels["na_ce_backward"];
                for (uint mode = 1; mode <= 3; mode++)
                {
                    uint curMode = mode;
                    _device.DispatchWithShared(
                        bwdKernel,
                        deviceBuffers: buffers,
                        sharedBuffer: sharedComm,
                        getWorkGroups: _ => (numRows, 1, 1),
                        getPushConstants: (devIdx, ptr) =>
                        {
                            *(NaCrossEntropyPushConstants*)ptr = new NaCrossEntropyPushConstants
                            {
                                NumRows = numRows,
                                ShardVocab = shardVocabs[devIdx],
                                VocabOffset = vocabOffsets[devIdx],
                                DeviceIndex = (uint)devIdx,
                                DeviceCount = (uint)_device.DeviceCount,
                                ValidCount = effectiveValidCount,
                                Mode = curMode,
                                Alpha = alpha,
                                T = T
                            };
                        },
                        pushConstantSize: 36);
                }
            }

            // 5. Скачиваем потери по строкам и усредняем по числу валидных (не-pad) токенов
            float[] losses = new float[numRows];
            fixed (float* pLosses = losses)
                _device.DownloadBuffer(rowLossesBuf, (IntPtr)pLosses, numRows * sizeof(float));

            double totalLoss = 0.0;
            for (int i = 0; i < losses.Length; i++) totalLoss += losses[i];
            float meanLoss = validCount > 0 ? (float)(totalLoss / ((float)validCount/batch_size)) : 0.0f;
            //Console.WriteLine($"[CE CPU] meanLoss={meanLoss:F4}, minRow={losses.Min():F4}, maxRow={losses.Max():F4}");

            var lossTensor = new Tensor(new float[] { meanLoss }, new[] { 1 }, _device, $"{layerId}_loss", requiresGrad: logits.RequiresGrad);
            //HostReturner.PrintTensor(lossTensor, "значение выходного тензора");
            if (lossTensor.RequiresGrad)
            {
                // Переиспользуем ваш готовый CrossEntropyOp!
                lossTensor.Creator = new CrossEntropyOp(logits, gradLogits, lossTensor, this);
            }

            return lossTensor;
        }

        #endregion
        #region ClipGradNorm
        [StructLayout(LayoutKind.Sequential)]
        private struct GradClipPushConstants
        {
            public uint Count;
            public float Scale;
        }

        public unsafe (float unscaledNorm, bool isValid) UnscaleAndClipGradNorm(
    IEnumerable<Tensor> parameters,
    float maxNorm = 1.0f,
    float lossScale = 1.0f)
        {
            const uint localSize = 256;
            double totalNormSq = 0.0;

            // 1. Считаем сумму квадратов масштабированных градиентов на GPU
            foreach (var param in parameters)
            {
                if (!param.RequiresGrad || param.Grad == null) continue;

                var gradBuf = param.Grad.DataBuffer;
                bool isReplicated = _device.DeviceCount > 1 && gradBuf.ShardElementCounts[0] == param.Size;
                int activeDevs = isReplicated ? 1 : _device.DeviceCount;

                uint maxGroups = 0;
                for (int d = 0; d < activeDevs; d++)
                {
                    uint groups = ((uint)gradBuf.ShardElementCounts[d] + localSize - 1) / localSize;
                    if (groups > maxGroups) maxGroups = groups;
                }
                if (maxGroups == 0) continue;

                var partialBuf = _device.CreateUniverseBuffer(
                    "grad_clip_partial", maxGroups * _device.DeviceCount, sizeof(float), MemoryAccess.DeviceOnly);
                for (int d = 0; d < _device.DeviceCount; d++)
                {
                    partialBuf.ShardElementCounts[d] = maxGroups;
                    partialBuf.ShardSizesBytes[d] = maxGroups * sizeof(float);
                }
                _device.FillZero(partialBuf);

                _device.Dispatch(
                    _kernels["grad_norm_sq"],
                    buffers: new[] { gradBuf, partialBuf },
                    getWorkGroups: devIdx =>
                    {
                        if (devIdx >= activeDevs) return (0, 1, 1);
                        uint count = (uint)gradBuf.ShardElementCounts[devIdx];
                        return ((count + localSize - 1) / localSize, 1, 1);
                    },
                    getPushConstants: (devIdx, ptr) =>
                    {
                        *(GradClipPushConstants*)ptr = new GradClipPushConstants
                        {
                            Count = (uint)gradBuf.ShardElementCounts[devIdx],
                            Scale = 0.0f
                        };
                    },
                    pushConstantSize: 8);

                float[] partials = new float[maxGroups * activeDevs];
                fixed (float* pPartials = partials)
                    _device.DownloadBuffer(partialBuf, (IntPtr)pPartials, partials.Length * sizeof(float));

                for (int i = 0; i < partials.Length; i++)
                    totalNormSq += partials[i];
            }

            // 2. Вычисляем реальную (unscaled) норму градиентов
            float scaledNorm = (float)Math.Sqrt(totalNormSq);
            float unscaledNorm = scaledNorm / Math.Max(1e-6f, lossScale);

            // Если в FP16 произошло переполнение (Inf/NaN), отклоняем этот шаг (аналог GradScaler)
            if (float.IsNaN(unscaledNorm) || float.IsInfinity(unscaledNorm))
                return (unscaledNorm, false);

            // 3. Объединяем Unscale (1 / lossScale) и Clipping в один коэффициент!
            float finalScale = 1.0f / Math.Max(1e-6f, lossScale);
            if (unscaledNorm > maxNorm)
            {
                finalScale *= maxNorm / (unscaledNorm + 1e-6f);
            }

            // Запускаем grad_scale только если множитель != 1.0
            if (Math.Abs(finalScale - 1.0f) > 1e-7f)
            {
                foreach (var param in parameters)
                {
                    if (!param.RequiresGrad || param.Grad == null) continue;
                    var gradBuf = param.Grad.DataBuffer;

                    _device.Dispatch(
                        _kernels["grad_scale"],
                        buffers: new[] { gradBuf, gradBuf },
                        getWorkGroups: devIdx =>
                        {
                            uint count = (uint)gradBuf.ShardElementCounts[devIdx];
                            return ((count + localSize - 1) / localSize, 1, 1);
                        },
                        getPushConstants: (devIdx, ptr) =>
                        {
                            *(GradClipPushConstants*)ptr = new GradClipPushConstants
                            {
                                Count = (uint)gradBuf.ShardElementCounts[devIdx],
                                Scale = finalScale
                            };
                        },
                        pushConstantSize: 8);
                }
            }

            return (unscaledNorm, true);
        }


        #endregion
        public unsafe Tensor ConcatTokens(Tensor visualTokens, Tensor textTokens, string opId = "vlm_concat")
        {
            int batch = visualTokens.Shape[0];
            if (textTokens.Shape[0] != batch)
                throw new ArgumentException($"Несовпадение Batch: visualTokens={batch}, textTokens={textTokens.Shape[0]}.");

            int visLen = visualTokens.Shape[1];
            int txtLen = textTokens.Shape[1];
            int dModel = visualTokens.Shape[2];
            int totalLen = visLen + txtLen;

            bool reqGrad = visualTokens.RequiresGrad || textTokens.RequiresGrad;
            var outTensor = new Tensor(new[] { batch, totalLen, dModel }, _device, $"{opId}_out", requiresGrad: reqGrad);

            int elemBytes = _device.DefaultDataType == DataType.Float16 ? sizeof(ushort) : sizeof(float);
            for (int d = 0; d < _device.DeviceCount; d++)
            {
                long shardDim = visualTokens.DataBuffer.ShardElementCounts[d] / ((long)batch * visLen);
                long visBytes = visLen * shardDim * elemBytes;
                long txtBytes = txtLen * shardDim * elemBytes;
                long rowOutBytes = visBytes + txtBytes;

                outTensor.DataBuffer.ShardElementCounts[d] = (long)batch * totalLen * shardDim;
                outTensor.DataBuffer.ShardSizesBytes[d] = batch * rowOutBytes;

                for (int b = 0; b < batch; b++)
                {
                    long dstBase = b * rowOutBytes;
                    _device.CopyBufferSlice(visualTokens.DataBuffer, b * visBytes, outTensor.DataBuffer, dstBase, visBytes, d);
                    _device.CopyBufferSlice(textTokens.DataBuffer, b * txtBytes, outTensor.DataBuffer, dstBase + visBytes, txtBytes, d);
                }
            }

            if (reqGrad)
                outTensor.Creator = new ConcatSeqOp(visualTokens, textTokens, outTensor, this, opId);

            return outTensor;
        }

        public unsafe (Tensor? gradVis, Tensor? gradTxt) ConcatTokensBackward(
            Tensor gradOutput, Tensor visualTokens, Tensor textTokens, string opId)
        {
            int batch = visualTokens.Shape[0];
            int visLen = visualTokens.Shape[1];
            int txtLen = textTokens.Shape[1];

            Tensor? gradVis = visualTokens.RequiresGrad
                ? new Tensor(visualTokens.Shape, _device, $"{opId}_grad_vis", requiresGrad: false)
                : null;
            Tensor? gradTxt = textTokens.RequiresGrad
                ? new Tensor(textTokens.Shape, _device, $"{opId}_grad_txt", requiresGrad: false)
                : null;

            int elemBytes = _device.DefaultDataType == DataType.Float16 ? sizeof(ushort) : sizeof(float);
            for (int d = 0; d < _device.DeviceCount; d++)
            {
                long shardDim = visualTokens.DataBuffer.ShardElementCounts[d] / ((long)batch * visLen);
                long visBytes = visLen * shardDim * elemBytes;
                long txtBytes = txtLen * shardDim * elemBytes;
                long rowOutBytes = visBytes + txtBytes;

                if (gradVis != null)
                {
                    gradVis.DataBuffer.ShardElementCounts[d] = (long)batch * visLen * shardDim;
                    gradVis.DataBuffer.ShardSizesBytes[d] = batch * visBytes;
                }
                if (gradTxt != null)
                {
                    gradTxt.DataBuffer.ShardElementCounts[d] = (long)batch * txtLen * shardDim;
                    gradTxt.DataBuffer.ShardSizesBytes[d] = batch * txtBytes;
                }

                for (int b = 0; b < batch; b++)
                {
                    long srcBase = b * rowOutBytes;
                    if (gradVis != null)
                        _device.CopyBufferSlice(gradOutput.DataBuffer, srcBase, gradVis.DataBuffer, b * visBytes, visBytes, d);
                    if (gradTxt != null)
                        _device.CopyBufferSlice(gradOutput.DataBuffer, srcBase + visBytes, gradTxt.DataBuffer, b * txtBytes, txtBytes, d);
                }
            }

            return (gradVis, gradTxt);
        }

        #region MonarchLinaer
        [StructLayout(LayoutKind.Sequential)]
        private struct MonarchPushConstants
        {
            public uint NumTokens;
            public uint InFeatures;
            public uint OutFeatures;
            public uint Bin;
            public uint Nin;
            public uint Bout;
            public uint Nout;
            public uint HasBias;
        }

        public unsafe Tensor MonarchLinearForward(
            Tensor x,
            Tensor wR,
            Tensor wL,
            Tensor? bias,
            int bIn, int nIn, int bOut, int nOut,
            string layerId = "monarch")
        {
            if (_device.DeviceCount > 1)
                throw new NotSupportedException("MonarchLinear в текущей версии поддерживает DeviceCount == 1.");

            int inFeatures = bIn * nIn;
            int outFeatures = bOut * nOut;
            uint numTokens = (uint)(x.Size / inFeatures);

            // Выходная форма сохраняет все ведущие оси x (например [Batch, SeqLen, OutFeatures])
            int[] outShape = (int[])x.Shape.Clone();
            outShape[^1] = outFeatures;

            bool reqGrad = x.RequiresGrad || wR.RequiresGrad || wL.RequiresGrad || (bias != null && bias.RequiresGrad);
            var y = new Tensor(outShape, _device, $"{layerId}_out", requiresGrad: reqGrad);

            // Промежуточный буфер MidBuf [NumTokens, Bin, Nout] в FP32 для Backward
            var midBuf = _device.CreateUniverseBuffer(
                $"{layerId}_mid", (long)numTokens * bIn * nOut, sizeof(float), MemoryAccess.DeviceOnly);

            var dummy = x.DataBuffer;
            var biasBuf = bias != null ? bias.DataBuffer : dummy;
            uint hasBias = bias != null ? 1u : 0u;
            uint totalThreads = numTokens * (uint)outFeatures;
            const uint localSize = 256;

            _device.Dispatch(
                _kernels["monarch_forward"],
                buffers: new[] { x.DataBuffer, wR.DataBuffer, wL.DataBuffer, biasBuf, y.DataBuffer, midBuf, dummy, dummy, dummy, dummy },
                getWorkGroups: _ => ((totalThreads + localSize - 1) / localSize, 1, 1),
                getPushConstants: (_, ptr) =>
                {
                    *(MonarchPushConstants*)ptr = new MonarchPushConstants
                    {
                        NumTokens = numTokens,
                        InFeatures = (uint)inFeatures,
                        OutFeatures = (uint)outFeatures,
                        Bin = (uint)bIn,
                        Nin = (uint)nIn,
                        Bout = (uint)bOut,
                        Nout = (uint)nOut,
                        HasBias = hasBias
                    };
                },
                pushConstantSize: 32);

            if (reqGrad)
            {
                y.Creator = new MonarchLinearOp(x, wR, wL, bias, y, midBuf, bIn, nIn, bOut, nOut, this, layerId);
            }

            return y;
        }

        public unsafe (Tensor? gradX, Tensor? gradWR, Tensor? gradWL, Tensor? gradBias) MonarchLinearBackward(
            Tensor gradOutput,
            Tensor x,
            Tensor wR,
            Tensor wL,
            Tensor? bias,
            VirtualBuffer midBuf,
            int bIn, int nIn, int bOut, int nOut,
            string layerId)
        {
            uint inFeatures = (uint)(bIn * nIn);
            uint outFeatures = (uint)(bOut * nOut);
            uint numTokens = (uint)(x.Size / inFeatures);

            Tensor? gradX = x.RequiresGrad ? new Tensor(x.Shape, _device, $"{layerId}_grad_x", requiresGrad: false) : null;
            Tensor? gradWR = wR.RequiresGrad ? new Tensor(wR.Shape, _device, $"{layerId}_grad_wr", requiresGrad: false) : null;
            Tensor? gradWL = wL.RequiresGrad ? new Tensor(wL.Shape, _device, $"{layerId}_grad_wl", requiresGrad: false) : null;
            Tensor? gradBias = (bias != null && bias.RequiresGrad)
                ? new Tensor(bias.Shape, _device, $"{layerId}_grad_b", requiresGrad: false)
                : null;

            var dummy = x.DataBuffer;
            const uint localSize = 256;

            // 1. Градиент по входу GradX
            if (gradX != null)
            {
                uint threadsX = numTokens * inFeatures;
                _device.Dispatch(
                    _kernels["monarch_backward_x"],
                    buffers: new[] { x.DataBuffer, wR.DataBuffer, wL.DataBuffer, dummy, dummy, midBuf,
                             gradOutput.DataBuffer, gradX.DataBuffer, dummy, dummy },
                    getWorkGroups: _ => ((threadsX + localSize - 1) / localSize, 1, 1),
                    getPushConstants: (_, ptr) =>
                    {
                        *(MonarchPushConstants*)ptr = new MonarchPushConstants
                        {
                            NumTokens = numTokens,
                            InFeatures = inFeatures,
                            OutFeatures = outFeatures,
                            Bin = (uint)bIn,
                            Nin = (uint)nIn,
                            Bout = (uint)bOut,
                            Nout = (uint)nOut,
                            HasBias = 0
                        };
                    },
                    pushConstantSize: 32);
            }

            // 2. Градиенты по весам WR и WL через частичные вклады + ReduceColumnsSum
            if (gradWR != null || gradWL != null)
            {
                var gradWRPart = _device.CreateFloatBuffer($"{layerId}_grad_wr_part", (long)numTokens * wR.Size, MemoryAccess.DeviceOnly);
                var gradWLPart = _device.CreateFloatBuffer($"{layerId}_grad_wl_part", (long)numTokens * wL.Size, MemoryAccess.DeviceOnly);

                uint threadsW = numTokens * (uint)bIn * (uint)nOut;
                _device.Dispatch(
                    _kernels["monarch_backward_weights"],
                    buffers: new[] { x.DataBuffer, wR.DataBuffer, wL.DataBuffer, dummy, dummy, midBuf,
                             gradOutput.DataBuffer, dummy, gradWRPart, gradWLPart },
                    getWorkGroups: _ => ((threadsW + localSize - 1) / localSize, 1, 1),
                    getPushConstants: (_, ptr) =>
                    {
                        *(MonarchPushConstants*)ptr = new MonarchPushConstants
                        {
                            NumTokens = numTokens,
                            InFeatures = inFeatures,
                            OutFeatures = outFeatures,
                            Bin = (uint)bIn,
                            Nin = (uint)nIn,
                            Bout = (uint)bOut,
                            Nout = (uint)nOut,
                            HasBias = 0
                        };
                    },
                    pushConstantSize: 32);

                if (gradWR != null) ReduceColumnsSum(gradWRPart, gradWR.DataBuffer, numTokens);
                if (gradWL != null) ReduceColumnsSum(gradWLPart, gradWL.DataBuffer, numTokens);
            }

            // 3. Градиент по Bias (сумма gradOutput по всем токенам)
            if (gradBias != null)
            {
                ReduceColumnsSum(gradOutput.DataBuffer, gradBias.DataBuffer, numTokens);
            }

            return (gradX, gradWR, gradWL, gradBias);
        }

        #endregion
        #region BellFlashAttention
        [StructLayout(LayoutKind.Sequential)]
        private struct BellFlashAttnFwdPushConstants
        {
            public uint BatchHeads;
            public uint ShardQHeads;
            public uint NumGroups;
            public uint QSeqLen;
            public uint KvSeqLen;
            public uint KvStrideSeq;
            public uint HeadDim;
            public float Scale;
            public uint IsCausal;
            public uint PosOffset;
            public float BaseC;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct BellFlashAttnBwdPushConstants
        {
            public uint BatchHeads;
            public uint SeqLen;
            public uint HeadDim;
            public float Scale;
            public uint IsCausal;
            public uint Mode;
            public float BaseC;
        }

        public unsafe Tensor BellFlashAttention(
            Tensor q, Tensor k, Tensor v,
            bool isCausal = true,
            float? customScale = null,
            float baseC = 1.7f * MathF.E,
            int posOffset = 0,
            string layerId = "bell_fa")
        {
            if (baseC <= MathF.E)
                throw new ArgumentException($"baseC ({baseC}) должен быть > e ({MathF.E}), чтобы функция имела форму колокола.");

            uint batch = (uint)q.Shape[0];
            uint totalQHeads = (uint)q.Shape[1];
            uint qSeqLen = (uint)q.Shape[2];
            uint headDim = (uint)q.Shape[3];

            uint totalKvHeads = (uint)k.Shape[1];
            uint kvSeqLen = (uint)k.Shape[2];
            uint numGroups = totalQHeads / totalKvHeads;
            float scale = customScale ?? (1.0f / MathF.Sqrt(headDim));

            bool reqGrad = q.RequiresGrad || k.RequiresGrad || v.RequiresGrad;
            var output = new Tensor(q.Shape, _device, $"{layerId}_out", requiresGrad: reqGrad);

            long lElements = (long)batch * totalQHeads * qSeqLen;
            var logSumExpBuf = _device.CreateUniverseBuffer($"{layerId}_l", lElements, sizeof(float), MemoryAccess.DeviceOnly);

            uint[] shardBatchHeads = new uint[_device.DeviceCount];
            uint[] shardQHeadsArr = new uint[_device.DeviceCount];
            for (int i = 0; i < _device.DeviceCount; i++)
            {
                uint sHeads = (uint)(q.DataBuffer.ShardElementCounts[i] / (batch * qSeqLen * headDim));
                shardQHeadsArr[i] = sHeads;
                shardBatchHeads[i] = batch * sHeads;
                logSumExpBuf.ShardElementCounts[i] = (long)batch * sHeads * qSeqLen;
                logSumExpBuf.ShardSizesBytes[i] = logSumExpBuf.ShardElementCounts[i] * sizeof(float);
            }

            uint qBlocks = (qSeqLen + 15) / 16;
            _device.Dispatch(
                _kernels["bell_flash_attention_fwd"],
                buffers: new[] { q.DataBuffer, k.DataBuffer, v.DataBuffer, output.DataBuffer, logSumExpBuf },
                getWorkGroups: devIdx => (qBlocks, shardBatchHeads[devIdx], 1),
                getPushConstants: (devIdx, ptr) =>
                {
                    *(BellFlashAttnFwdPushConstants*)ptr = new BellFlashAttnFwdPushConstants
                    {
                        BatchHeads = shardBatchHeads[devIdx],
                        ShardQHeads = shardQHeadsArr[devIdx],
                        NumGroups = numGroups,
                        QSeqLen = qSeqLen,
                        KvSeqLen = kvSeqLen,
                        KvStrideSeq = kvSeqLen,
                        HeadDim = headDim,
                        Scale = scale,
                        IsCausal = isCausal ? 1u : 0u,
                        PosOffset = (uint)posOffset,
                        BaseC = baseC
                    };
                },
                pushConstantSize: 44);

            if (reqGrad)
            {
                output.Creator = new BellFlashAttentionOp(q, k, v, output, logSumExpBuf, scale, isCausal, baseC, this, layerId);
            }

            return output;
        }

        public unsafe (Tensor? dQ, Tensor? dK, Tensor? dV) BellFlashAttentionBackward(
            Tensor gradOutput, Tensor q, Tensor k, Tensor v, Tensor output,
            VirtualBuffer logSumExpBuf, float scale, bool isCausal, float baseC, string layerId)
        {
            uint batch = (uint)q.Shape[0];
            uint totalHeads = (uint)q.Shape[1];
            uint seqLen = (uint)q.Shape[2];
            uint headDim = (uint)q.Shape[3];

            Tensor? dQ = q.RequiresGrad ? new Tensor(q.Shape, _device, $"{layerId}_dq", requiresGrad: false) : null;
            Tensor? dK = k.RequiresGrad ? new Tensor(k.Shape, _device, $"{layerId}_dk", requiresGrad: false) : null;
            Tensor? dV = v.RequiresGrad ? new Tensor(v.Shape, _device, $"{layerId}_dv", requiresGrad: false) : null;

            var dBuf = _device.CreateUniverseBuffer($"{layerId}_d", (long)batch * totalHeads * seqLen, sizeof(float), MemoryAccess.DeviceOnly);
            uint[] shardBatchHeads = new uint[_device.DeviceCount];
            for (int i = 0; i < _device.DeviceCount; i++)
            {
                uint sHeads = (uint)(q.DataBuffer.ShardElementCounts[i] / (batch * seqLen * headDim));
                shardBatchHeads[i] = batch * sHeads;
                dBuf.ShardElementCounts[i] = (long)batch * sHeads * seqLen;
                dBuf.ShardSizesBytes[i] = dBuf.ShardElementCounts[i] * sizeof(float);
            }

            var dummy = q.DataBuffer;
            var buffers = new[]
            {
        q.DataBuffer, k.DataBuffer, v.DataBuffer, output.DataBuffer, gradOutput.DataBuffer,
        logSumExpBuf, dBuf,
        dQ != null ? dQ.DataBuffer : dummy,
        dK != null ? dK.DataBuffer : dummy,
        dV != null ? dV.DataBuffer : dummy
    };

            uint numBlocks = (seqLen + 15) / 16;
            var kernel = _kernels["bell_flash_attention_bwd"];

            void RunStage(uint mode)
            {
                _device.Dispatch(
                    kernel,
                    buffers: buffers,
                    getWorkGroups: devIdx => (numBlocks, shardBatchHeads[devIdx], 1),
                    getPushConstants: (devIdx, ptr) =>
                    {
                        *(BellFlashAttnBwdPushConstants*)ptr = new BellFlashAttnBwdPushConstants
                        {
                            BatchHeads = shardBatchHeads[devIdx],
                            SeqLen = seqLen,
                            HeadDim = headDim,
                            Scale = scale,
                            IsCausal = isCausal ? 1u : 0u,
                            Mode = mode,
                            BaseC = baseC
                        };
                    },
                    pushConstantSize: 28);
            }

            RunStage(1);
            if (dQ != null) RunStage(2);
            if (dK != null || dV != null) RunStage(3);

            return (dQ, dK, dV);
        }

        #endregion
        public Tensor RepeatBatchBackward(Tensor gradOutput, Tensor singleRowInput, int batchSize, string layerId)
        {
            var gradSingle = new Tensor(singleRowInput.Shape, _device, $"{layerId}_grad_pos", requiresGrad: false);
            // gradOutput имеет форму [batchSize, NumPatches * DVision], сворачиваем по batchSize строк в [1, NumPatches * DVision]
            ReduceColumnsSum(gradOutput.DataBuffer, gradSingle.DataBuffer, (uint)batchSize);
            return gradSingle;
        }
        public Tensor PixelUnshuffle2x2(Tensor x, int gridH, int gridW, string layerId = "pixel_unshuffle")
        {
            if (gridH % 2 != 0 || gridW % 2 != 0)
                throw new ArgumentException($"Размеры сетки патчей ({gridH}x{gridW}) должны делиться на 2.");

            int batch = x.Shape[0];
            int channels = x.Shape[2];
            int outH = gridH / 2;
            int outW = gridW / 2;

            // 1. Разворачиваем плоскую сетку в 5D: [Batch, outH, 2, outW, 2, C] -> объединяем в 5D [Batch, outH, 2, outW, 2 * C]
            var x5D = x.View(new[] { batch, outH, 2, outW, 2 * channels });

            // 2. Переставляем ось '2' (по высоте) рядом с '2 * C' (по ширине и каналам):
            // [Batch, outH, 2, outW, 2 * C] -> Permute(0, 1, 3, 2, 4) -> [Batch, outH, outW, 2, 2 * C]
            var permuted = Permute(x5D, new[] { 0, 1, 3, 2, 4 }, shardedAxis: -1, $"{layerId}.perm");

            // 3. Схлопываем в выходную форму [Batch, outH * outW, 4 * C]
            return permuted.View(new[] { batch, outH * outW, 4 * channels });
        }
        [StructLayout(LayoutKind.Sequential)]
        public struct PureBmmPushConstants
        {
            public uint M;
            public uint K;
            public uint N;
            public uint BatchStrideA;
            public uint BatchStrideB;
            public uint BatchStrideC;
            public uint TransA;
            public uint TransB;
        }

        public unsafe Tensor BatchedMatMul(
     Tensor a, Tensor b,
     bool transA = false, bool transB = false,
     string layerId = "bmm")
        {
            uint batch = (uint)a.Shape[0];
            uint m = transA ? (uint)a.Shape[2] : (uint)a.Shape[1];
            uint k = transA ? (uint)a.Shape[1] : (uint)a.Shape[2];
            uint n = transB ? (uint)b.Shape[1] : (uint)b.Shape[2];

            bool reqGrad = a.RequiresGrad || b.RequiresGrad;
            var c = new Tensor(new[] { (int)batch, (int)m, (int)n }, _device,
                $"{layerId}_c", requiresGrad: reqGrad);

            var kernel = _kernels["bmm_tiled"];
            const uint TS = 64;
            uint batchStrideB = (b.Shape[0] == 1) ? 0u : (k * n);

            _device.Dispatch(
                kernel,
                buffers: new[] { a.DataBuffer, b.DataBuffer, c.DataBuffer },
                getWorkGroups: _ => ((n + TS - 1) / TS, (m + TS - 1) / TS, batch),
                getPushConstants: (_, ptr) =>
                {
                    *(PureBmmPushConstants*)ptr = new PureBmmPushConstants
                    {
                        M = m,
                        K = k,
                        N = n,
                        BatchStrideA = m * k,
                        BatchStrideB = batchStrideB,
                        BatchStrideC = m * n,
                        TransA = transA ? 1u : 0u,
                        TransB = transB ? 1u : 0u
                    };
                },
                pushConstantSize: (uint)sizeof(PureBmmPushConstants)
            );

            if (reqGrad)
            {
                c.Creator = new BmmOp(a, b, c, transA, transB, this, layerId);
            }

            return c;
        }
        #region ADD_BIAS
        [StructLayout(LayoutKind.Sequential)]
        public struct AddBiasPushConstants
        {
            public uint TotalElements;
            public uint ShardCols;
        }
        public unsafe Tensor AddBias(Tensor x, Tensor bias, string opId = "add_bias")
        {
            uint cols = (uint)bias.Shape[0];
            if (x.Shape[^1] != cols)
                throw new ArgumentException($"Последняя размерность X ({x.Shape[^1]}) должна совпадать с размером Bias ({cols}).");

            bool reqGrad = x.RequiresGrad || bias.RequiresGrad;
            var y = new Tensor(x.Shape, _device, $"{opId}_y", requiresGrad: reqGrad);

            Array.Copy(x.DataBuffer.ShardElementCounts, y.DataBuffer.ShardElementCounts, _device.DeviceCount);
            Array.Copy(x.DataBuffer.ShardSizesBytes, y.DataBuffer.ShardSizesBytes, _device.DeviceCount);

            var kernel = _kernels["add_bias"];
            const uint localSize = 256;

            _device.Dispatch(
                kernel,
                buffers: new[] { x.DataBuffer, bias.DataBuffer, y.DataBuffer },
                getWorkGroups: devIdx =>
                {
                    uint elems = (uint)x.DataBuffer.ShardElementCounts[devIdx];
                    return ((elems + localSize - 1) / localSize, 1, 1);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    *(AddBiasPushConstants*)ptr = new AddBiasPushConstants
                    {
                        TotalElements = (uint)x.DataBuffer.ShardElementCounts[devIdx],
                        ShardCols = (uint)bias.DataBuffer.ShardElementCounts[devIdx]
                    };
                },
                pushConstantSize: (uint)sizeof(AddBiasPushConstants)
            );

            if (reqGrad)
            {
                y.Creator = new AddBiasOp(x, bias, y, this, opId);
            }

            return y;
        }

        #endregion
        // В NnVkGlob.cs:
        public Tensor AllGatherColumnsTensor(Tensor x, string layerId)
        {
            if (_device.DeviceCount == 1) return x;

            uint totalRows = (uint)(x.Size / x.Shape[^1]);
            uint totalCols = (uint)x.Shape[^1];

            VirtualBuffer fullBuf = AllGatherColumns(x.DataBuffer, totalRows, totalCols, $"{layerId}_gather");

            // Создаём реплицированный тензор с полным размером на каждом GPU
            var fullTensor = new Tensor(x.Shape, _device, $"{layerId}_full_x", requiresGrad: x.RequiresGrad, existingBuffer: fullBuf);
            for (int d = 0; d < _device.DeviceCount; d++)
            {
                fullTensor.DataBuffer.ShardElementCounts[d] = x.Size;
                fullTensor.DataBuffer.ShardSizesBytes[d] = x.Size * (_device.DefaultDataType == DataType.Float16 ? 2 : 4);
            }

            if (x.RequiresGrad)
            {
                fullTensor.Creator = new AllGatherColumnsOp(x, fullTensor, this);
            }

            return fullTensor;
        }


    }
}
