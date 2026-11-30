using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using cstorchvk.core;
using cstorchvk.autograd;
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
                var actKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    actPath,
                    new[] { "activation_forward", "activation_backward" },
                    bindingCount: 3,
                    pushConstantSize: (uint)sizeof(ActivationPushConstants));

                _kernels["activation_forward"] = actKernels["activation_forward"];
                _kernels["activation_backward"] = actKernels["activation_backward"];
            }

            // 2. Распределенный RMSNorm (GLSL-модуль: точка входа "main", 7 bindings [0..6])
            string rmsPath = Path.Combine(spvDir, "rmsnorm_tp.spv");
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
foreach(var key in redKernels.Keys)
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
            string bmmPermutePath= Path.Combine(spvDir, $"bmm_permute_tiled.spv");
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
                    new[] { "tensor_permute", "rope_apply" },
                    bindingCount: 2,
                    pushConstantSize: 64); // Максимум из PermutePushConstants (56 байт) и RopePushConstants (24 байта)

                _kernels["tensor_permute"] = layoutKernels["tensor_permute"];
                _kernels["rope_apply"] = layoutKernels["rope_apply"];
            }
            // 5. FlashAttention Forward (GLSL: точка входа "main", 5 bindings [0..4], PushConstants = 20 байт)
            string flashFwdPath = Path.Combine(spvDir, "flash_attention_fwd.spv");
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
            string flashBwdPath = Path.Combine(spvDir, "flash_attention_bwd.spv");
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
                var binKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    binOpsPath,
                    new[] { "binary_forward", "binary_mul_backward" },
                    bindingCount: 5,
                    pushConstantSize: 8);

                _kernels["binary_forward"] = binKernels["binary_forward"];
                _kernels["binary_mul_backward"] = binKernels["binary_mul_backward"];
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
            string cePath = Path.Combine(spvDir, "cross_entropy_tp.spv");
            if (File.Exists(cePath))
            {
                var ceKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    cePath,
                    new[] { "main" },
                    bindingCount: 5,
                    pushConstantSize: 28);

                _kernels["cross_entropy_tp"] = ceKernels["main"];
            }
            // 7. RWKV Token Shift (Slang: 2 точки входа, max 5 bindings, PushConstants = 16 байт)
            string tokenShiftPath = Path.Combine(spvDir, $"rwkv_token_shift_{suffix}.spv");
            if (File.Exists(tokenShiftPath))
            {
                var tsKernels = JITProgramCache.LoadFromCompiledFile(
                    _device,
                    tokenShiftPath,
                    new[] { "token_shift_forward", "token_shift_backward" },
                    bindingCount: 5,
                    pushConstantSize: 16); // 4 * sizeof(uint)

                _kernels["token_shift_forward"] = tsKernels["token_shift_forward"];
                _kernels["token_shift_backward"] = tsKernels["token_shift_backward"];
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

        public unsafe Tensor RmsNorm(Tensor x, Tensor gamma, string layerId, float eps = 1e-6f)
        {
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
                // Для 1 GPU просто копируем из fullPartialPerGpu в targetShardedBuf
                _device.Dispatch(
                    _kernels["all_gather_copy_from_shared"], // Обычное поэлементное копирование
                    buffers: new[] { fullPartialPerGpu, targetShardedBuf },
                    getWorkGroups: _ => (((uint)matrixElems + 255) / 256, 1, 1),
                    getPushConstants: (_, ptr) =>
                    {
                        *(CollectivePushConstants*)ptr = new CollectivePushConstants { NumRows = numRows, TotalCols = totalCols };
                    },
                    pushConstantSize: (uint)sizeof(CollectivePushConstants)
                );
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
        private struct PermutePushConstants
        {
            public uint TotalElements;
            public uint Rank;
            public uint Shape0, Shape1, Shape2, Shape3;
            public uint OutStride0, OutStride1, OutStride2, OutStride3;
            public uint Perm0, Perm1, Perm2, Perm3;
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

        /// <summary>
        /// Переставляет оси 2D/3D/4D тензора. Поддерживает шардирование по оси Heads.
        /// </summary>
        public unsafe Tensor Permute(Tensor x, int[] dims, int shardedAxis = -1, string layerId = "permute")
        {
#if false
            Console.WriteLine($"{x.Shape.Length},{dims.Length}");
#endif
            int rank = x.Shape.Length;
            if (dims.Length != rank || rank > 4)
                throw new ArgumentException("Permute поддерживает тензоры размерности от 2 до 4.");

            int[] newShape = new int[rank];
            for (int i = 0; i < rank; i++) newShape[i] = x.Shape[dims[i]];

            // Определяем, на какую ось переместилась шардированная размерность
            int actualSrcShardAxis = shardedAxis == -1 ? rank - 1 : shardedAxis;
            int newShardAxis = Array.IndexOf(dims, actualSrcShardAxis);

            var y = new Tensor(newShape, _device, $"{layerId}_y", requiresGrad: x.RequiresGrad);

            // Если шардированная ось переместилась (например, с оси 2 на ось 1), обновляем распределение шардов в буфере Y
            // (количество элементов на каждом GPU остается неизменным!)
            Array.Copy(x.DataBuffer.ShardElementCounts, y.DataBuffer.ShardElementCounts, _device.DeviceCount);
            Array.Copy(x.DataBuffer.ShardSizesBytes, y.DataBuffer.ShardSizesBytes, _device.DeviceCount);

            var kernel = _kernels["tensor_permute"];
            const uint localSize = 256;

            _device.Dispatch(
                kernel,
                buffers: new[] { x.DataBuffer, y.DataBuffer },
                getWorkGroups: devIdx =>
                {
                    uint elems = (uint)x.DataBuffer.ShardElementCounts[devIdx];
                    return ((elems + localSize - 1) / localSize, 1, 1);
                },
                getPushConstants: (devIdx, ptr) =>
                {
                    // Вычисляем локальную форму входного шарда на devIdx
                    int[] localInShape = new int[4] { 1, 1, 1, 1 };
                    int[] localOutShape = new int[4] { 1, 1, 1, 1 };

                    int globalShardDim = x.Shape[actualSrcShardAxis];
                    long otherDimsProduct = x.Size / globalShardDim;
                    int localShardDim = (int)(x.DataBuffer.ShardElementCounts[devIdx] / otherDimsProduct);

                    for (int i = 0; i < rank; i++)
                        localInShape[i] = (i == actualSrcShardAxis) ? localShardDim : x.Shape[i];

                    for (int i = 0; i < rank; i++)
                        localOutShape[i] = localInShape[dims[i]];

                    // Страйды выходного локального шарда
                    uint[] outStrides = new uint[4] { 1, 1, 1, 1 };
                    uint curStride = 1;
                    for (int i = rank - 1; i >= 0; i--)
                    {
                        outStrides[i] = curStride;
                        curStride *= (uint)localOutShape[i];
                    }

                    *(PermutePushConstants*)ptr = new PermutePushConstants
                    {
                        TotalElements = (uint)x.DataBuffer.ShardElementCounts[devIdx],
                        Rank = (uint)rank,
                        Shape0 = (uint)localInShape[0],
                        Shape1 = (uint)localInShape[1],
                        Shape2 = (uint)localInShape[2],
                        Shape3 = (uint)localInShape[3],
                        OutStride0 = outStrides[0],
                        OutStride1 = outStrides[1],
                        OutStride2 = outStrides[2],
                        OutStride3 = outStrides[3],
                        Perm0 = (uint)(rank > 0 ? dims[0] : 0),
                        Perm1 = (uint)(rank > 1 ? dims[1] : 1),
                        Perm2 = (uint)(rank > 2 ? dims[2] : 2),
                        Perm3 = (uint)(rank > 3 ? dims[3] : 3)
                    };
                },
                pushConstantSize: (uint)sizeof(PermutePushConstants)
            );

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
            public uint QSeqLen;
            public uint KvSeqLen;
            public uint KvStrideSeq;
            public uint HeadDim;
            public float Scale;
            public uint IsCausal;
            public uint PosOffset;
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
    string layerId = "flash_attn")
        {
            uint batch = (uint)q.Shape.First();
            uint totalHeads = (uint)q.Shape.Skip(1).First();
            uint qSeqLen = (uint)q.Shape.Skip(2).First();
            uint headDim = (uint)q.Shape.Last();
            float scale = 1.0f / MathF.Sqrt(headDim);

            bool useCache = kvCacheK != null && kvCacheV != null;
            uint kvSeqLen = useCache ? (posOffset + qSeqLen) : qSeqLen;
            uint kvStrideSeq = useCache ? maxCacheSeqLen : qSeqLen;

            VirtualBuffer activeK = useCache ? kvCacheK! : k.DataBuffer;
            VirtualBuffer activeV = useCache ? kvCacheV! : v.DataBuffer;

            bool reqGrad = !useCache && (q.RequiresGrad || k.RequiresGrad || v.RequiresGrad);
            var output = new Tensor(q.Shape, _device, $"{layerId}_out", requiresGrad: reqGrad);

            // Сохраняем распределение шардов по головам
            Array.Copy(q.DataBuffer.ShardElementCounts, output.DataBuffer.ShardElementCounts, _device.DeviceCount);
            Array.Copy(q.DataBuffer.ShardSizesBytes, output.DataBuffer.ShardSizesBytes, _device.DeviceCount);

            // Буфер LogSumExp формы [Batch, TotalHeads, QSeqLen]
            var logSumExpBuf = _device.CreateUniverseBuffer(
                $"{layerId}_lse",
                (long)batch * totalHeads * qSeqLen,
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
                    uint shardBatchHeads = (uint)(q.DataBuffer.ShardElementCounts[devIdx] / (qSeqLen * headDim));
                    *(FlashAttnFwdPushConstants*)ptr = new FlashAttnFwdPushConstants
                    {
                        BatchHeads = shardBatchHeads,
                        QSeqLen = qSeqLen,
                        KvSeqLen = kvSeqLen,
                        KvStrideSeq = kvStrideSeq,
                        HeadDim = headDim,
                        Scale = scale,
                        IsCausal = isCausal ? 1u : 0u,
                        PosOffset = posOffset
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

        public unsafe Tensor CrossEntropyLoss(Tensor logits, int[] targetIds, string layerId = "ce")
        {
            uint vocabSize = (uint)logits.Shape.Last();
            uint numRows = (uint)(logits.Size / vocabSize);
            if (targetIds.Length != numRows)
                throw new ArgumentException($"Длина targetIds ({targetIds.Length}) не совпадает с числом токенов ({numRows}).");

            uint validCount = (uint)targetIds.Count(id => id >= 0);

            // Реплицируем targetIds на все GPU
            var targetBuf = _device.CreateUniverseBuffer($"{layerId}_targets", numRows * _device.DeviceCount, sizeof(int), MemoryAccess.DeviceOnly);
            int[] repTargets = new int[numRows * _device.DeviceCount];
            for (int i = 0; i < _device.DeviceCount; i++)
            {
                targetBuf.ShardElementCounts[i] = numRows;
                targetBuf.ShardSizesBytes[i] = numRows * sizeof(int);
                Array.Copy(targetIds, 0, repTargets, i * (int)numRows, (int)numRows);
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
                            ValidCount = validCount,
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
            float meanLoss = validCount > 0 ? (float)(totalLoss / validCount) : 0.0f;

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

        #endregion
    }
}
