// В MonarchLinear.cs (namespace cstorchvk.nn):
using System;
using System.Collections.Generic;
using cstorchvk.compiler;
using cstorchvk.core;

namespace cstorchvk.nn
{
    public class MonarchLinear : IDisposable
    {
        private readonly NnVkGlob _nn;
        private readonly string _layerId;

        public int InFeatures { get; }
        public int OutFeatures { get; }
        public int Bin { get; }
        public int Nin { get; }
        public int Bout { get; }
        public int Nout { get; }

        public Tensor WeightR { get; } // [Bin, Nin, Nout]
        public Tensor WeightL { get; } // [Nout, Bin, Bout]
        public Tensor? Bias { get; }   // [OutFeatures]

        public MonarchLinear(
            VirtualDevice device,
            NnVkGlob nn,
            int inFeatures,
            int outFeatures,
            bool hasBias = true,
            string layerId = "monarch")
        {
            _nn = nn;
            _layerId = layerId;
            InFeatures = inFeatures;
            OutFeatures = outFeatures;

            (Bin, Nin) = FactorizeBalanced(inFeatures);
            (Bout, Nout) = FactorizeBalanced(outFeatures);

            WeightR = new Tensor(new[] { Bin, Nin, Nout }, device, $"{layerId}.weight_r", requiresGrad: true);
            WeightL = new Tensor(new[] { Nout, Bin, Bout }, device, $"{layerId}.weight_l", requiresGrad: true);

            // Сохранение дисперсии сигнала: Var(y) == Var(x) при stdR * stdL = 1 / sqrt(Nin * Bin) = 1 / sqrt(InFeatures)
            float stdR = 1.0f / MathF.Sqrt(Nin);
            float stdL = 1.0f / MathF.Sqrt(Bin);
            var rng = new Random(layerId.GetHashCode());

            HostSender.ToDevice(GenerateNormal((int)WeightR.Size, stdR, rng), WeightR);
            HostSender.ToDevice(GenerateNormal((int)WeightL.Size, stdL, rng), WeightL);

            if (hasBias)
            {
                Bias = new Tensor(new[] { outFeatures }, device, $"{layerId}.bias", requiresGrad: true);
                device.FillZero(Bias.DataBuffer);
            }
        }

        public Tensor Forward(Tensor x)
        {
            int[] origShape = x.Shape;
            int totalTokens = (int)(x.Size / InFeatures);

            // 1. [TotalTokens, Bin, Nin] -> [Bin, TotalTokens, Nin]
            var xPerm = _nn.Permute(x.View(new[] { totalTokens, Bin, Nin }), new[] { 1, 0, 2 }, layerId: $"{_layerId}_perm1");

            // 2. BMM #1: [Bin, TotalTokens, Nin] * [Bin, Nin, Nout] -> [Bin, TotalTokens, Nout]
            var mid = _nn.BatchedMatMul(xPerm, WeightR, layerId: $"{_layerId}_bmm1");

            // 3. [Bin, TotalTokens, Nout] -> [Nout, TotalTokens, Bin]
            var midPerm = _nn.Permute(mid, new[] { 2, 1, 0 }, layerId: $"{_layerId}_perm2");

            // 4. BMM #2: [Nout, TotalTokens, Bin] * [Nout, Bin, Bout] -> [Nout, TotalTokens, Bout]
            var out3d = _nn.BatchedMatMul(midPerm, WeightL, layerId: $"{_layerId}_bmm2");

            // 5. [Nout, TotalTokens, Bout] -> [TotalTokens, Nout, Bout] -> исходная форма
            var outPerm = _nn.Permute(out3d, new[] { 1, 0, 2 }, layerId: $"{_layerId}_perm3");

            int[] finalShape = (int[])origShape.Clone();
            finalShape[^1] = OutFeatures;
            var y = outPerm.View(finalShape);

            if (Bias != null)
            {
                y = _nn.AddBias(y, Bias, $"{_layerId}_bias");
            }

            return y;
        }




        public static (int b, int n) FactorizeBalanced(int dim)
        {
            int root = (int)Math.Sqrt(dim);
            for (int b = root; b >= 1; b--)
            {
                if (dim % b == 0)
                    return (b, dim / b);
            }
            return (1, dim);
        }

        public IEnumerable<Tensor> Parameters()
        {
            yield return WeightR;
            yield return WeightL;
            if (Bias != null) yield return Bias;
        }

        private static float[] GenerateNormal(int count, float std, Random rng)
        {
            float[] arr = new float[count];
            for (int i = 0; i < count; i += 2)
            {
                double u1 = Math.Max(1e-7, rng.NextDouble());
                double u2 = rng.NextDouble();
                double mag = std * Math.Sqrt(-2.0 * Math.Log(u1));
                arr[i] = (float)(mag * Math.Cos(2.0 * Math.PI * u2));
                if (i + 1 < count)
                    arr[i + 1] = (float)(mag * Math.Sin(2.0 * Math.PI * u2));
            }
            return arr;
        }

        public void Dispose()
        {
            WeightR.Dispose();
            WeightL.Dispose();
            Bias?.Dispose();
        }
    }
}
