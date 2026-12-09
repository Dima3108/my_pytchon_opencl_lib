using System;
using System.Collections.Generic;
using cstorchvk.compiler;
using cstorchvk.core;

namespace cstorchvk.nn
{
    public class ModelInputLayer : IDisposable
    {
        private readonly VirtualDevice _device;
        private readonly NnVkGlob _nn;
        private readonly string _layerId;

        public Embedding TokenEmbeddings { get; }
        public Tensor NormGamma { get; } // Форма: [dModel], шардируется по ShardDim

        public ModelInputLayer(VirtualDevice device, NnVkGlob nn, int vocabSize, int dModel, string layerId = "input")
        {
            if (dModel % device.DeviceCount != 0)
                throw new ArgumentException($"dModel ({dModel}) должен делиться на число GPU ({device.DeviceCount}).");

            _device = device;
            _nn = nn;
            _layerId = layerId;

            TokenEmbeddings = new Embedding(device, nn, vocabSize, dModel, $"{layerId}.emb");

            // Веса RMSNorm инициализируются единицами (1.0f)
            NormGamma = new Tensor(new[] { dModel }, device, $"{layerId}.norm_gamma", requiresGrad: true);
            float[] ones = new float[dModel];
            Array.Fill(ones, 1.0f);
            HostSender.ToDevice(ones, NormGamma);
        }

        public Tensor Forward(int[] tokenIds, int[] batchSeqShape)
        {
            var emb = TokenEmbeddings.Forward(tokenIds, batchSeqShape);
           // Console.WriteLine($"[FP16 CHECK] Layer Embedding max = {HostReturner.ToCpu(emb).Max(MathF.Abs)}");
            return _nn.RmsNorm(emb, NormGamma, $"{_layerId}.norm");
        }

        public IEnumerable<Tensor> Parameters()
        {
            yield return TokenEmbeddings.Weight;
            yield return NormGamma;
        }

        public void Dispose()
        {
            TokenEmbeddings.Dispose();
            NormGamma.Dispose();
        }
    }
}
