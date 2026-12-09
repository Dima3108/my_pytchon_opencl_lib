using System;
using System.Collections.Generic;
using System.Linq;
using cstorchvk.compiler;
using cstorchvk.core;
using cstorchvk.io;
using cstorchvk.nn;

namespace cstorchvk.gemma
{
    public class GemmaConfig
    {
        public int VocabSize { get; init; } = 256000;
        public int DModel { get; init; } = 2304;
        public int NumLayers { get; init; } = 26;
        public int NumHeads { get; init; } = 8;
        public int NumKvHeads { get; init; } = 4;
        public int HeadDim { get; init; } = 256; // Примечание: для текущего FlashAttention кратно 16 и <= 128
        public int FfnHiddenDim { get; init; } = 9216;
        public int MaxSeqLen { get; init; } = 2048;
        public float RopeTheta { get; init; } = 10000.0f;
        public float AttnLogitSoftCap { get; init; } = 50.0f;
        public float FinalLogitSoftCap { get; init; } = 30.0f;
        public float RmsNormEps { get; init; } = 1e-6f;

        /// <summary>
        /// Компактная конфигурация Gemma-2 для быстрого обучения и тестов на локальных GPU.
        /// </summary>
        public static GemmaConfig TinyTest(int vocabSize = 256, int maxSeqLen = 128) => new()
        {
            VocabSize = vocabSize,
            DModel = 128,
            NumLayers = 2,
            NumHeads = 4,
            NumKvHeads = 2,   // GQA 2:1
            HeadDim = 32,     // <= 128 и кратно 16
            FfnHiddenDim = 256,
            MaxSeqLen = maxSeqLen,
            RopeTheta = 10000.0f,
            AttnLogitSoftCap = 50.0f,
            FinalLogitSoftCap = 30.0f
        };
    }

    public class GemmaLM : IDisposable
    {
        private readonly VirtualDevice _device;
        private readonly NnVkGlob _nn;

        public GemmaConfig Config { get; }
        public ScaledEmbedding TokenEmbedding { get; }
        public GemmaBlock[] Layers { get; }
        public ZeroCenteredRMSNorm FinalNorm { get; }
        public TiedLmHead LmHead { get; }

        public GemmaLM(VirtualDevice device, NnVkGlob nn, GemmaConfig config, string modelPrefix = "model")
        {
            _device = device ?? throw new ArgumentNullException(nameof(device));
            _nn = nn ?? throw new ArgumentNullException(nameof(nn));
            Config = config ?? throw new ArgumentNullException(nameof(config));

            // 1. Масштабированный Embedding (выход * sqrt(DModel))
            TokenEmbedding = new ScaledEmbedding(device, nn, config.VocabSize, config.DModel, $"{modelPrefix}.embed_tokens");

            // 2. Стек блоков Gemma 2/3
            Layers = new GemmaBlock[config.NumLayers];
            for (int i = 0; i < config.NumLayers; i++)
            {
                Layers[i] = new GemmaBlock(
                    device,
                    nn,
                    config.DModel,
                    config.NumHeads,
                    config.NumKvHeads,
                    config.HeadDim,
                    config.FfnHiddenDim,
                    config.RopeTheta,
                    config.AttnLogitSoftCap,
                    config.RmsNormEps,
                    layerId: $"{modelPrefix}.layers.{i}");
            }

            // 3. Финальная Zero-Centered нормализация
            FinalNorm = new ZeroCenteredRMSNorm(device, nn, config.DModel, config.RmsNormEps, $"{modelPrefix}.norm");

            // 4. Выходной слой, разделяющий матрицу весов с TokenEmbedding + Final Soft-Capping
            LmHead = new TiedLmHead(nn, TokenEmbedding.Weight, config.FinalLogitSoftCap, $"{modelPrefix}.tied_lm_head");
        }

        public Tensor Forward(int[] tokenIds, int batch, int seqLen, uint posOffset = 0, KVCache? kvCache = null)
        {
            if (tokenIds.Length != batch * seqLen)
                throw new ArgumentException($"Ожидалось {batch * seqLen} токенов, получено {tokenIds.Length}.");

            var h = TokenEmbedding.Forward(tokenIds, new[] { batch, seqLen });
            //Console.WriteLine($"[Gemma] h0 emb max: {HostReturner.ToCpu(h).Max(MathF.Abs)}");
            HostReturner.PrintTensor(h, "h0 emb", true);
            for (int i = 0; i < Config.NumLayers; i++)
                h = Layers[i].Forward(h, posOffset, kvCache, layerIndex: i);
            //Console.WriteLine($"[Gemma] h_layers max: {HostReturner.ToCpu(h).Max(MathF.Abs)}");

            var hNorm = FinalNorm.Forward(h);
            //Console.WriteLine($"[Gemma] hNorm max: {HostReturner.ToCpu(hNorm).Max(MathF.Abs)}");
            HostReturner.PrintTensor(hNorm, "gemma_hnorm", true);

            var outLogits = LmHead.Forward(hNorm);
            HostReturner.PrintTensor(outLogits, "gemma_out", true);
            //Console.WriteLine($"[Gemma] outLogits max: {HostReturner.ToCpu(outLogits).Max(MathF.Abs)}");
            return outLogits;
        }

        public Tensor ForwardLoss(int[] inputTokenIds, int[] targetTokenIds, int batch, int seqLen)
        {
            var logits = Forward(inputTokenIds, batch, seqLen, posOffset: 0, kvCache: null);
            return _nn.CrossEntropyLoss(logits, targetTokenIds,layerId: "gemma_ce_loss");
        }

        /// <summary>
        /// Быстрая авторегрессионная генерация с GQA KV-Cache (использует NumKvHeads вместо NumHeads!).
        /// </summary>
        public int[] Generate(
            int[] promptTokens,
            int maxNewTokens,
            float temperature = 0.8f,
            int topK = 40,
            int eosTokenId = -1,
            int seed = 42)
        {
            if (promptTokens == null || promptTokens.Length == 0)
                throw new ArgumentException("Промпт не может быть пустым.");

            var rng = new Random(seed);
            var generated = new List<int>(promptTokens);

            int initialLen = Math.Min(promptTokens.Length, Config.MaxSeqLen - 1);
            int[] initialPrompt = promptTokens.Skip(promptTokens.Length - initialLen).ToArray();

            // Создаём KV-Cache только под NumKvHeads — экономия VRAM в (NumHeads / NumKvHeads) раз!
            using var kvCache = new KVCache(
                _device,
                Config.NumLayers,
                Config.NumKvHeads,
                Config.MaxSeqLen,
                Config.HeadDim,
                "gemma_kv_cache");

            // 1. Prefill
            var prefillLogits = Forward(initialPrompt, batch: 1, seqLen: initialLen, kvCache: kvCache);
            float[] prefillHost = HostReturner.ToCpu(prefillLogits);

            float[] lastLogits = new float[Config.VocabSize];
            Array.Copy(prefillHost, (initialLen - 1) * Config.VocabSize, lastLogits, 0, Config.VocabSize);

            int nextToken = SampleToken(lastLogits, temperature, topK, rng);
            generated.Add(nextToken);

            if (eosTokenId >= 0 && nextToken == eosTokenId)
                return generated.ToArray();

            // 2. Decode (по 1 токену)
            for (int step = 1; step < maxNewTokens; step++)
            {
                if (kvCache.CurrentSeqLen >= Config.MaxSeqLen)
                    break;

                var stepLogits = Forward(new int[] { nextToken }, batch: 1, seqLen: 1, kvCache: kvCache);
                float[] stepHost = HostReturner.ToCpu(stepLogits);

                nextToken = SampleToken(stepHost, temperature, topK, rng);
                generated.Add(nextToken);

                if (eosTokenId >= 0 && nextToken == eosTokenId)
                    break;
            }

            return generated.ToArray();
        }

        private int SampleToken(float[] logits, float temperature, int topK, Random rng)
        {
            if (temperature <= 1e-5f)
            {
                int bestIdx = 0;
                float bestVal = logits.First();
                for (int i = 1; i < logits.Length; i++)
                {
                    if (logits[i] > bestVal)
                    {
                        bestVal = logits[i];
                        bestIdx = i;
                    }
                }
                return bestIdx;
            }

            int k = Math.Clamp(topK, 1, logits.Length);
            var topCandidates = logits
                .Select((val, idx) => (Val: val / temperature, Idx: idx))
                .OrderByDescending(x => x.Val)
                .Take(k)
                .ToArray();

            float maxLogit = topCandidates.First().Val;
            double sumExp = 0.0;
            double[] probs = new double[k];

            for (int i = 0; i < k; i++)
            {
                probs[i] = Math.Exp(topCandidates[i].Val - maxLogit);
                sumExp += probs[i];
            }

            double r = rng.NextDouble() * sumExp;
            double cumulative = 0.0;
            for (int i = 0; i < k; i++)
            {
                cumulative += probs[i];
                if (r <= cumulative)
                    return topCandidates[i].Idx;
            }

            return topCandidates.Last().Idx;
        }

        public IEnumerable<Tensor> Parameters()
        {
            // TokenEmbedding.Weight передаётся 1 раз (TiedLmHead использует его же)
            yield return TokenEmbedding.Weight;

            foreach (var layer in Layers)
            {
                foreach (var p in layer.Parameters())
                    yield return p;
            }

            yield return FinalNorm.Gamma;
        }

        public void SaveWeights(string filePath, bool saveAsFloat16 = false)
            => SafeTensorsSerializer.Save(filePath, Parameters(), saveAsFloat16);

        public void LoadWeights(string filePath, bool strict = true)
            => SafeTensorsSerializer.Load(filePath, Parameters(), strict);

        public void Dispose()
        {
            TokenEmbedding.Dispose();
            foreach (var layer in Layers)
                layer.Dispose();
            FinalNorm.Dispose();
        }
    }
}
