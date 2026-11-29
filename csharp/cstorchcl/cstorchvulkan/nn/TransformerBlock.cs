using System;
using System.Collections.Generic;
using cstorchvk.compiler;
using cstorchvk.core;

namespace cstorchvk.nn
{
    public class TransformerBlock : IDisposable
    {
        private readonly VirtualDevice _device;
        private readonly NnVkGlob _nn;
        private readonly string _layerId;

        // Нормализация перед Attention и перед MLP
        public Tensor Norm1Gamma { get; }
        public Tensor Norm2Gamma { get; }

        // Блок внимания
        public MultiHeadAttention Attention { get; }

        // Блок SwiGLU MLP (Gate, Up, Down)
        public Linear WGate { get; }
        public Linear WUp { get; }
        public Linear WDown { get; }

        public TransformerBlock(
            VirtualDevice device,
            NnVkGlob nn,
            int dModel,
            int numHeads,
            int ffnHiddenDim,
            bool isCausal = true,
            float ropeTheta = 10000.0f,
            string layerId = "block0")
        {
            _device = device ?? throw new ArgumentNullException(nameof(device));
            _nn = nn ?? throw new ArgumentNullException(nameof(nn));
            _layerId = layerId;

            // 1. Инициализация весов RMSNorm (единицы)
            float[] ones = new float[dModel];
            Array.Fill(ones, 1.0f);

            Norm1Gamma = new Tensor(ones, new[] { dModel }, device, $"{layerId}.norm1.gamma", requiresGrad: true);
            Norm2Gamma = new Tensor(ones, new[] { dModel }, device, $"{layerId}.norm2.gamma", requiresGrad: true);

            // 2. Multi-Head Attention с RoPE и FlashAttention
            Attention = new MultiHeadAttention(device, nn, dModel, numHeads, isCausal, ropeTheta, $"{layerId}.attn");

            // 3. SwiGLU Feed-Forward Network
            WGate = new Linear(device, nn, dModel, ffnHiddenDim, $"{layerId}.ffn.w_gate");
            WUp = new Linear(device, nn, dModel, ffnHiddenDim, $"{layerId}.ffn.w_up");
            WDown = new Linear(device, nn, ffnHiddenDim, dModel, $"{layerId}.ffn.w_down");
        }

        public Tensor Forward(Tensor x, uint posOffset = 0)
        {
            // --- Подблок 1: Pre-RMSNorm -> Multi-Head Attention -> Residual Add ---
            var norm1 = _nn.RmsNorm(x, Norm1Gamma, $"{_layerId}.rms1");
            var attnOut = Attention.Forward(norm1, posOffset);
            var h = _nn.Add(x, attnOut, $"{_layerId}.res1");

            // --- Подблок 2: Pre-RMSNorm -> SwiGLU MLP -> Residual Add ---
            var norm2 = _nn.RmsNorm(h, Norm2Gamma, $"{_layerId}.rms2");

            var gate = WGate.Forward(norm2);
            var gateAct = _nn.SiLU(gate, $"{_layerId}.silu");
            var up = WUp.Forward(norm2);

            // Поэлементное умножение SwiGLU (локально на каждом GPU!)
            var swiglu = _nn.Mul(gateAct, up, $"{_layerId}.swiglu_mul");

            var ffnOut = WDown.Forward(swiglu);
            return _nn.Add(h, ffnOut, $"{_layerId}.res2");
        }

        public IEnumerable<Tensor> Parameters()
        {
            yield return Norm1Gamma;
            yield return Norm2Gamma;

            foreach (var p in Attention.Parameters())
                yield return p;

            yield return WGate.Weight; yield return WGate.Bias;
            yield return WUp.Weight; yield return WUp.Bias;
            yield return WDown.Weight; yield return WDown.Bias;
        }

        public void Dispose()
        {
            Norm1Gamma.Dispose();
            Norm2Gamma.Dispose();
            Attention.Dispose();
            WGate.Dispose();
            WUp.Dispose();
            WDown.Dispose();
        }
    }
}

