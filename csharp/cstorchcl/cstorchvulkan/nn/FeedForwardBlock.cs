using System;
using System.Collections.Generic;
using cstorchvk.compiler;
using cstorchvk.core;

namespace cstorchvk.nn
{
    public class Dropout
    {
        private readonly NnVkGlob _nn;
        private readonly float _prob;
        private readonly string _layerId;

        public bool IsTraining { get; set; } = true;

        public Dropout(NnVkGlob nn, float prob = 0.1f, string layerId = "dropout")
        {
            _nn = nn;
            _prob = prob;
            _layerId = layerId;
        }

        public Tensor Forward(Tensor x)
            => _nn.Dropout(x, _prob, IsTraining, _layerId);
    }

    public class FeedForwardBlock : IDisposable
    {
        private readonly NnVkGlob _nn;
        private readonly string _layerId;

        public Linear Linear1 { get; }
        public Linear Linear2 { get; }
        public Dropout DropoutLayer { get; }

        public FeedForwardBlock(VirtualDevice device, NnVkGlob nn, int dModel, float dropout = 0.1f, string layerId = "ffn")
        {
            _nn = nn;
            _layerId = layerId;

            Linear1 = new Linear(device, nn, dModel, dModel * 4, $"{layerId}.linear1");
            Linear2 = new Linear(device, nn, dModel * 4, dModel, $"{layerId}.linear2");
            DropoutLayer = new Dropout(nn, dropout, $"{layerId}.dropout");
        }

        public Tensor Forward(Tensor x)
        {
            var h = _nn.SiLU(Linear1.Forward(x), $"{_layerId}.silu");
            h = DropoutLayer.Forward(h);
            return Linear2.Forward(h);
        }

        public IEnumerable<Tensor> Parameters()
        {
            yield return Linear1.Weight; yield return Linear1.Bias;
            yield return Linear2.Weight; yield return Linear2.Bias;
        }

        public void Dispose()
        {
            Linear1.Dispose();
            Linear2.Dispose();
        }
    }

    public class SwiGLUFFN : IDisposable
    {
        private readonly NnVkGlob _nn;
        private readonly string _layerId;

        public Linear W1 { get; }
        public Linear W2 { get; }
        public Linear W3 { get; }

        public SwiGLUFFN(VirtualDevice device, NnVkGlob nn, int dModel, int dFf, string layerId = "swiglu")
        {
            _nn = nn;
            _layerId = layerId;

            W1 = new Linear(device, nn, dModel, dFf, $"{layerId}.w1");
            W3 = new Linear(device, nn, dModel, dFf, $"{layerId}.w3");
            W2 = new Linear(device, nn, dFf, dModel, $"{layerId}.w2");
        }

        public Tensor Forward(Tensor x)
        {
            var gate = _nn.SiLU(W1.Forward(x), $"{_layerId}.silu");
            var up = W3.Forward(x);
            var fused = _nn.Mul(gate, up, $"{_layerId}.mul");
            return W2.Forward(fused);
        }

        public IEnumerable<Tensor> Parameters()
        {
            yield return W1.Weight; yield return W1.Bias;
            yield return W3.Weight; yield return W3.Bias;
            yield return W2.Weight; yield return W2.Bias;
        }

        public void Dispose()
        {
            W1.Dispose();
            W3.Dispose();
            W2.Dispose();
        }
    }
}
