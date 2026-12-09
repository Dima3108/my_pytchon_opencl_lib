using cstorchvk.compiler;
using cstorchvk.core;
using cstorchvulkan.nn;

namespace cstorchvk.nn
{
    public class DeepLinearBlock : IDisposable
    {
        private readonly NnVkGlob _nn;
        private readonly string _layerId;

        public Tensor Norm1Gamma { get; } // [dModel]
        public CausalConv1d LocalConv { get; }
        public LinearMemoryBlock Memory { get; }
        public Dropout Dropout1 { get; }

        public Tensor Norm2Gamma { get; } // [dModel]
        public SwiGLUFFN Ffn { get; }
        public Dropout Dropout2 { get; }

        public DeepLinearBlock(
            VirtualDevice device,
            NnVkGlob nn,
            int dModel,
            int dState = 70,
            float dropout = 0.1f,
            string layerId = "block")
        {
            _nn = nn;
            _layerId = layerId;

            Norm1Gamma = CreateOnesTensor(device, dModel, $"{layerId}.norm1_gamma");
            LocalConv = new CausalConv1d(device, nn, dModel, kernelSize: 4, $"{layerId}.conv");
            Memory = new LinearMemoryBlock(device, nn, dModel, dState, $"{layerId}.ssm");
            Dropout1 = new Dropout(nn, dropout, $"{layerId}.drop1");

            Norm2Gamma = CreateOnesTensor(device, dModel, $"{layerId}.norm2_gamma");

            // Выравниваем d_ff вверх до кратного (DeviceCount * 16) для эффективного тайлинга bmm_permute_tiled
            int rawDff = (int)(2 * dModel * 4 / 3);
            int align = device.DeviceCount * 16;
            int dFf = ((rawDff + align - 1) / align) * align;

            Ffn = new SwiGLUFFN(device, nn, dModel, dFf, $"{layerId}.ffn");
            Dropout2 = new Dropout(nn, dropout, $"{layerId}.drop2");
        }
        static bool HasNaN(Tensor t) => HostReturner.ToCpu(t).Any(v => float.IsNaN(v) || float.IsInfinity(v));
        public Tensor Forward(Tensor x, ref VirtualBuffer? hiddenState)
        {
            // Ветка 1: Pre-Norm -> CausalConv1d -> LinearMemoryBlock -> Dropout -> Residual
            //Console.WriteLine("\n-----------------------\n");
            var normed1 = _nn.RmsNorm(x, Norm1Gamma, $"{_layerId}.norm1");
            var convOut = LocalConv.Forward(normed1);
            var ssmOut = Memory.Forward(convOut, ref hiddenState);
            var dropOut = Dropout1.Forward(ssmOut);
            var h1 = _nn.Add(x, dropOut, $"{_layerId}.res1");

            //Console.WriteLine($"[NaN CHECK {_layerId}] x={HasNaN(x)}, norm1={HasNaN(normed1)}, conv={HasNaN(convOut)}, ssm={HasNaN(ssmOut)}, drop={HasNaN(dropOut)}");

            // Ветка 2: Pre-Norm -> SwiGLUFFN -> Dropout -> Residual
            var normed2 = _nn.RmsNorm(h1, Norm2Gamma, $"{_layerId}.norm2");
            //Console.WriteLine($"[FP16 CHECK] DeepLinearBlock  ветка 2 norm2 weight max= {HostReturner.ToCpu(Norm2Gamma).Max(MathF.Abs)}");
            //Console.WriteLine($"[FP16 CHECK] DeepLinearBlock  ветка 2 norm2 результат max= {HostReturner.ToCpu(normed2).Max(MathF.Abs)}");
            var ffnOut = Ffn.Forward(normed2);
            //Console.WriteLine($"[FP16 CHECK] DeepLinearBlock  ветка 2 SwiGLUFFN результат max= {HostReturner.ToCpu(ffnOut).Max(MathF.Abs)}");
            //Console.WriteLine("\n-----------------------\n");
            return _nn.Add(h1, Dropout2.Forward(ffnOut), $"{_layerId}.res2");
        }

        public void SetTraining(bool isTraining)
        {
            Dropout1.IsTraining = isTraining;
            Dropout2.IsTraining = isTraining;
        }

        public IEnumerable<Tensor> Parameters()
        {
            yield return Norm1Gamma;
            foreach (var p in LocalConv.Parameters()) yield return p;
            foreach (var p in Memory.Parameters()) yield return p;
            yield return Norm2Gamma;
            foreach (var p in Ffn.Parameters()) yield return p;
        }

        private static Tensor CreateOnesTensor(VirtualDevice device, int dModel, string id)
        {
            var t = new Tensor(new[] { dModel }, device, id, requiresGrad: true);
            float[] ones = new float[dModel];
            Array.Fill(ones, 1.0f);
            HostSender.ToDevice(ones, t);
            return t;
        }

        public void Dispose()
        {
            Norm1Gamma.Dispose();
            LocalConv.Dispose();
            Memory.Dispose();
            Norm2Gamma.Dispose();
            Ffn.Dispose();
        }
    }
}

