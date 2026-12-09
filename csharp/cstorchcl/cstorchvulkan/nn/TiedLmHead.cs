using cstorchvk.compiler;
using cstorchvk.core;

namespace cstorchvk.nn
{
    /// <summary>
    /// Выходной слой языковой модели с общими весами (Tied Embeddings) и Final Logit Soft-Capping (стандарт Gemma 2).
    /// </summary>
    public class TiedLmHead
    {
        private readonly NnVkGlob _nn;
        private readonly Tensor _sharedEmbeddingWeight;
        private readonly float _finalLogitSoftCap;
        private readonly string _layerId;

        public TiedLmHead(NnVkGlob nn, Tensor sharedEmbeddingWeight, float finalLogitSoftCap = 30.0f, string layerId = "tied_lm_head")
        {
            _nn = nn ?? throw new ArgumentNullException(nameof(nn));
            _sharedEmbeddingWeight = sharedEmbeddingWeight ?? throw new ArgumentNullException(nameof(sharedEmbeddingWeight));
            _finalLogitSoftCap = finalLogitSoftCap;
            _layerId = layerId;
        }

        public Tensor Forward(Tensor x)
        {
            var rawLogits = _nn.TiedLinearForward(x, _sharedEmbeddingWeight, _layerId);
            HostReturner.PrintTensor(rawLogits, "tied_lm_rawLogits", true);
            return _finalLogitSoftCap > 0.0f
                ? _nn.LogitSoftCap(rawLogits, _finalLogitSoftCap, $"{_layerId}.softcap")
                : rawLogits;
        }
    }
}