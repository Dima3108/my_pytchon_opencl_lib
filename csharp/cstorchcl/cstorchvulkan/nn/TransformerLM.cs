using System;
using System.Collections.Generic;
using System.Linq;
using cstorchvk.compiler;
using cstorchvk.core;
using cstorchvk.io;

namespace cstorchvk.nn
{
    public class TransformerLM : IDisposable
    {
        private readonly VirtualDevice _device;
        private readonly NnVkGlob _nn;

        public int VocabSize { get; }
        public int DModel { get; }
        public int NumLayers { get; }
        public int NumHeads { get; }
        public int FfnHiddenDim { get; }
        public int MaxSeqLen { get; }

        public Embedding TokenEmbedding { get; }
        public TransformerBlock[] Layers { get; }
        public Tensor FinalNormGamma { get; }
        public Linear LmHead { get; }

        public TransformerLM(
            VirtualDevice device,
            NnVkGlob nn,
            int vocabSize,
            int dModel,
            int numLayers,
            int numHeads,
            int ffnHiddenDim,
            int maxSeqLen = 2048,
            float ropeTheta = 10000.0f,
            string modelPrefix = "model")
        {
            _device = device ?? throw new ArgumentNullException(nameof(device));
            _nn = nn ?? throw new ArgumentNullException(nameof(nn));

            VocabSize = vocabSize;
            DModel = dModel;
            NumLayers = numLayers;
            NumHeads = numHeads;
            FfnHiddenDim = ffnHiddenDim;
            MaxSeqLen = maxSeqLen;

            // 1. Таблица эмбеддингов токенов [VocabSize, DModel]
            TokenEmbedding = new Embedding(device, nn, vocabSize, dModel, $"{modelPrefix}.embed_tokens");

            // 2. Стек из NumLayers блоков трансформера
            Layers = new TransformerBlock[numLayers];
            for (int i = 0; i < numLayers; i++)
            {
                Layers[i] = new TransformerBlock(
                    device,
                    nn,
                    dModel,
                    numHeads,
                    ffnHiddenDim,
                    isCausal: true,
                    ropeTheta: ropeTheta,
                    layerId: $"{modelPrefix}.layers.{i}");
            }

            // 3. Финальная нормализация RMSNorm перед выходным слоем
            float[] ones = new float[dModel];
            Array.Fill(ones, 1.0f);
            FinalNormGamma = new Tensor(ones, new[] { dModel }, device, $"{modelPrefix}.norm.gamma", requiresGrad: true);

            // 4. Выходной классификатор словаря [DModel, VocabSize]
            LmHead = new Linear(device, nn, dModel, vocabSize, $"{modelPrefix}.lm_head");
        }

        

        /// <summary>
        /// Вычисляет логиты и функцию потерь CrossEntropyLoss для одного шага обучения.
        /// </summary>
        public Tensor ForwardLoss(int[] inputTokenIds, int[] targetTokenIds, int batch, int seqLen)
        {
            var logits = Forward(inputTokenIds, batch, seqLen, posOffset: 0);
            return _nn.CrossEntropyLoss(logits, targetTokenIds,layerId: "lm_ce_loss");
        }

        // В классе TransformerLM:
        public Tensor Forward(int[] tokenIds, int batch, int seqLen, uint posOffset = 0, KVCache? kvCache = null)
        {
            if (tokenIds.Length != batch * seqLen)
                throw new ArgumentException($"Ожидалось {batch * seqLen} токенов, получено {tokenIds.Length}.");

            var h = TokenEmbedding.Forward(tokenIds, new[] { batch, seqLen });

            for (int i = 0; i < NumLayers; i++)
            {
                h = Layers[i].Forward(h, posOffset, kvCache, layerIndex: i);
            }

            // После того как все слои обновили свои слоты кэша, сдвигаем счётчик позиции кэша
            kvCache?.Advance(seqLen);

            var hNorm = _nn.RmsNorm(h, FinalNormGamma, "final_rms");
            return LmHead.Forward(hNorm);
        }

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

            // Если промпт длиннее MaxSeqLen, берём хвост длиной MaxSeqLen - 1
            int initialLen = Math.Min(promptTokens.Length, MaxSeqLen - 1);
            int[] initialPrompt = promptTokens.Skip(promptTokens.Length - initialLen).ToArray();

            using var kvCache = new KVCache(_device, NumLayers, NumHeads, MaxSeqLen, DModel / NumHeads, "gen_kv_cache");

            // 1. PREFILL: прогоняем весь промпт за 1 вызов, заполняя KV-Cache
            var prefillLogits = Forward(initialPrompt, batch: 1, seqLen: initialLen, kvCache: kvCache);
            float[] prefillHost = HostReturner.ToCpu(prefillLogits);

            float[] lastLogits = new float[VocabSize];
            Array.Copy(prefillHost, (initialLen - 1) * VocabSize, lastLogits, 0, VocabSize);

            int nextToken = SampleToken(lastLogits, temperature, topK, rng);
            generated.Add(nextToken);

            if (eosTokenId >= 0 && nextToken == eosTokenId)
                return generated.ToArray();

            // 2. DECODE: генерируем по 1 токену за шаг (seqLen = 1), читая историю из KV-Cache
            for (int step = 1; step < maxNewTokens; step++)
            {
                if (kvCache.CurrentSeqLen >= MaxSeqLen)
                    break; // Достигнут предел окна контекста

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
            // Жадный выбор (argmax), если температура <= 0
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

            // Применяем температуру и выбираем Top-K кандидатов
            int k = Math.Clamp(topK, 1, logits.Length);
            var topCandidates = logits
                .Select((val, idx) => (Val: val / temperature, Idx: idx))
                .OrderByDescending(x => x.Val)
                .Take(k)
                .ToArray();

            // Softmax по Top-K кандидатам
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

        /// <summary>
        /// Возвращает все обучаемые параметры модели для передачи в AdamW или SafeTensorsSerializer.
        /// </summary>
        public IEnumerable<Tensor> Parameters()
        {
            yield return TokenEmbedding.Weight;

            foreach (var layer in Layers)
            {
                foreach (var p in layer.Parameters())
                    yield return p;
            }

            yield return FinalNormGamma;
            yield return LmHead.Weight;
            yield return LmHead.Bias;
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
            FinalNormGamma.Dispose();
            LmHead.Dispose();
        }
    }
}
