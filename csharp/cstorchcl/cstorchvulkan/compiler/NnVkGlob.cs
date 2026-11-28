using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using cstorchvk.core;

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
            // if (y.RequiresGrad) y.Creator = new ActivationOp(x, y, opType, alpha, this);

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

            var compiled = JITProgramCache.CompileFromSource(
                _device,
                glslSource,
                ShaderLanguage.GLSL,
                new[] { kernelName },
                bindingCount: (uint)(count * 2),
                pushConstantSize: (uint)(count * sizeof(uint))
            );

            VulkanKernel kernel = compiled[kernelName];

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

            // if (reqGrad) y.Creator = new RMSNormOp(x, gamma, y, invRmsCache, this, layerId);
            return y;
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

            // if (y.RequiresGrad) y.Creator = new SoftmaxOp(x, y, this);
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
    }
}
