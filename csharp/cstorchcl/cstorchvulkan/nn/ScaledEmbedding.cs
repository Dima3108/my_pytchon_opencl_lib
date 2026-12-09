using cstorchvk.compiler;
using cstorchvk.core;

namespace cstorchvk.nn
{
    /// <summary>
    /// Эмбеддинг с масштабированием выхода на sqrt(DModel) (стандарт Gemma 1/2/3).
    /// </summary>
    public class ScaledEmbedding : IDisposable
    {
        private readonly VirtualDevice _device;
        private readonly NnVkGlob _nn;
        private readonly float _scale;
        private readonly string _layerId;

        public Tensor Weight { get; }

        public ScaledEmbedding(VirtualDevice device, NnVkGlob nn, int vocabSize, int dModel, string layerId = "scaled_emb")
        {
            _device = device;
            _nn = nn;
            _scale = MathF.Sqrt(dModel);
            _layerId = layerId;

            Weight = new Tensor(new[] { vocabSize, dModel }, device, $"{layerId}.Weight", requiresGrad: true);

            var rand = new Random(42);
            float[] hostWeights = new float[Weight.Size];
            for (int i = 0; i < hostWeights.Length; i++)
                hostWeights[i] = (float)(rand.NextDouble() * 0.04 - 0.02);

            HostSender.ToDevice(hostWeights, Weight);
        }

        public Tensor Forward(int[] tokenIds, int[] batchSeqShape)
            => _nn.ScaledEmbeddingForward(tokenIds, batchSeqShape, Weight, _scale, _layerId);

        public void Dispose() => Weight.Dispose();
    }

    /// <summary>
    /// Zero-Centered RMSNorm: y = norm(x) * (1.0 + gamma), где gamma инициализируется нулями (стандарт Gemma).
    /// </summary>
    public class ZeroCenteredRMSNorm : IDisposable
    {
        private readonly NnVkGlob _nn;
        private readonly float _eps;
        private readonly string _layerId;

        public Tensor Gamma { get; }

        public ZeroCenteredRMSNorm(VirtualDevice device, NnVkGlob nn, int dModel, float eps = 1e-6f, string layerId = "zero_rms")
        {
            _nn = nn;
            _eps = eps;
            _layerId = layerId;

            // В Gemma gamma инициализируется нулями (0.0f)
            Gamma = new Tensor(new[] { dModel }, device, $"{layerId}.gamma", requiresGrad: true);
            device.FillZero(Gamma.DataBuffer);
        }

        public Tensor Forward(Tensor x) => _nn.ZeroRmsNorm(x, Gamma, _layerId, _eps);

        public void Dispose() => Gamma.Dispose();
    }

    /// <summary>
    /// GeGLU Feed-Forward блок: (GELU(x * W_gate) * (x * W_up)) * W_down (стандарт Gemma).
    /// </summary>
    public class GeGLU : IDisposable
    {
        private readonly NnVkGlob _nn;
        private readonly string _layerId;

        public Linear WGate { get; }
        public Linear WUp { get; }
        public Linear WDown { get; }

        public GeGLU(VirtualDevice device, NnVkGlob nn, int dModel, int ffnHiddenDim, string layerId = "geglu")
        {
            _nn = nn;
            _layerId = layerId;

            WGate = new Linear(device, nn, dModel, ffnHiddenDim, $"{layerId}.w_gate");
            WUp = new Linear(device, nn, dModel, ffnHiddenDim, $"{layerId}.w_up");
            WDown = new Linear(device, nn, ffnHiddenDim, dModel, $"{layerId}.w_down");
        }

        public Tensor Forward(Tensor x)
        {
            var gate = WGate.Forward(x);
            var gateAct = _nn.GELU(gate, $"{_layerId}.gelu");
            var up = WUp.Forward(x);
            var gated = _nn.Mul(gateAct, up, $"{_layerId}.mul");
            return WDown.Forward(gated);
        }

        public IEnumerable<Tensor> Parameters()
        {
            yield return WGate.Weight; yield return WGate.Bias;
            yield return WUp.Weight; yield return WUp.Bias;
            yield return WDown.Weight; yield return WDown.Bias;
        }

        public void Dispose()
        {
            WGate.Dispose();
            WUp.Dispose();
            WDown.Dispose();
        }
    }
}