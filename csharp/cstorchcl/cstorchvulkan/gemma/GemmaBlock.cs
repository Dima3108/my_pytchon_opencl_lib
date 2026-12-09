using System;
using System.Collections.Generic;
using cstorchvk.compiler;
using cstorchvk.core;
using cstorchvk.nn;

namespace cstorchvk.gemma
{
    /// <summary>
    /// Блок декодера архитектуры Gemma 2 / Gemma 3:
    /// Pre- & Post-ZeroCenteredRMSNorm + GroupedQueryAttention (с Soft-Capping) + GeGLU MLP.
    /// </summary>
    public class GemmaBlock : IDisposable
    {
        private readonly NnVkGlob _nn;
        private readonly string _layerId;

        // В Gemma 2/3 используется 4 нормализации на каждый слой (до и после каждого подблока)
        public ZeroCenteredRMSNorm PreAttentionNorm { get; }
        public ZeroCenteredRMSNorm PostAttentionNorm { get; }
        public ZeroCenteredRMSNorm PreFeedForwardNorm { get; }
        public ZeroCenteredRMSNorm PostFeedForwardNorm { get; }

        public GroupedQueryAttention Attention { get; }
        public GeGLU FeedForward { get; }

        public GemmaBlock(
            VirtualDevice device,
            NnVkGlob nn,
            int dModel,
            int numHeads,
            int numKvHeads,
            int headDim,
            int ffnHiddenDim,
            float ropeTheta = 10000.0f,
            float attnSoftCap = 50.0f,
            float rmsEps = 1e-6f,
            string layerId = "model.layers.0")
        {
            _nn = nn ?? throw new ArgumentNullException(nameof(nn));
            _layerId = layerId;

            PreAttentionNorm = new ZeroCenteredRMSNorm(device, nn, dModel, rmsEps, $"{layerId}.input_layernorm");
            PostAttentionNorm = new ZeroCenteredRMSNorm(device, nn, dModel, rmsEps, $"{layerId}.post_attention_layernorm");
            PreFeedForwardNorm = new ZeroCenteredRMSNorm(device, nn, dModel, rmsEps, $"{layerId}.pre_feedforward_layernorm");
            PostFeedForwardNorm = new ZeroCenteredRMSNorm(device, nn, dModel, rmsEps, $"{layerId}.post_feedforward_layernorm");

            Attention = new GroupedQueryAttention(
                device,
                nn,
                dModel,
                numHeads,
                numKvHeads,
                headDim: headDim,
                isCausal: true,
                ropeTheta: ropeTheta,
                softCap: attnSoftCap,
                layerId: $"{layerId}.self_attn");

            FeedForward = new GeGLU(device, nn, dModel, ffnHiddenDim, $"{layerId}.mlp");
        }

        public Tensor Forward(Tensor x, uint posOffset = 0, KVCache? kvCache = null, int layerIndex = 0)
        {
            // 1. Подблок внимания: x + PostNorm(GQA(PreNorm(x)))
            var normIn = PreAttentionNorm.Forward(x);
            var attnOut = Attention.Forward(normIn, posOffset, kvCache, layerIndex);
            var attnPost = PostAttentionNorm.Forward(attnOut);
            var h = _nn.Add(x, attnPost, $"{_layerId}.res_attn");

            // 2. Подблок MLP: h + PostNorm(GeGLU(PreNorm(h)))
            var ffnIn = PreFeedForwardNorm.Forward(h);
            var ffnOut = FeedForward.Forward(ffnIn);
            var ffnPost = PostFeedForwardNorm.Forward(ffnOut);
            return _nn.Add(h, ffnPost, $"{_layerId}.res_ffn");
        }

        public IEnumerable<Tensor> Parameters()
        {
            yield return PreAttentionNorm.Gamma;
            yield return PostAttentionNorm.Gamma;
            yield return PreFeedForwardNorm.Gamma;
            yield return PostFeedForwardNorm.Gamma;

            foreach (var p in Attention.Parameters())
                yield return p;

            foreach (var p in FeedForward.Parameters())
                yield return p;
        }

        public void Dispose()
        {
            PreAttentionNorm.Dispose();
            PostAttentionNorm.Dispose();
            PreFeedForwardNorm.Dispose();
            PostFeedForwardNorm.Dispose();
            Attention.Dispose();
            FeedForward.Dispose();
        }
    }
}
