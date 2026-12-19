using cstorchvk.compiler;
using cstorchvk.core;
using cstorchvk.io;
using cstorchvk.nn;
using cstorchvulkan.nn;
using Silk.NET.Vulkan;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

namespace MultimodalTrainer
{
    public static unsafe class MultimodalInferenceValidator
    {
        public static void Run(
            string imagesListPath = "test_multimodal.txt",
            string weightsPath = @"C:\LLModels\ImageToTextDatasets\manifests\multimodal_vlm_v2.safetensors",
            string tokenizerPath = @"C:\LLModels\ImageToTextDatasets\manifests\multimodal_HYBSPEED.json")
        {
            if (!File.Exists(imagesListPath))
            {
                File.WriteAllLines(imagesListPath, new[]
                {
                    "# Укажите пути к тестовым изображениям (капчи, скриншоты HTML/IDE, фотографии):",
                    @"C:\LLModels\ImageToTextDatasets\captcha_10k\000001.jpg",
                    @"C:\LLModels\ImageToTextDatasets\real_html\35.JPG"
                });
                Console.WriteLine($"Создан шаблон {imagesListPath}. Добавьте пути к картинкам и перезапустите.");
                return;
            }

            var imagePaths = File.ReadAllLines(imagesListPath)
                .Select(l => l.Trim().Trim('"'))
                .Where(l => !string.IsNullOrWhiteSpace(l) && !l.StartsWith("#"))
                .ToArray();

            if (imagePaths.Length == 0 || !File.Exists(weightsPath) || !File.Exists(tokenizerPath))
            {
                Console.WriteLine("Проверьте наличие списка картинок, весов модели и файла словаря.");
                return;
            }

            // 1. Загружаем двуязычный словарь
            var tokenizer = new HybridSeedTokenizer();
            tokenizer.LoadFromJson(tokenizerPath);

            int padId = tokenizer.SpecialTokens.GetValueOrDefault("[PAD]", 0);
            int unkId = tokenizer.SpecialTokens.GetValueOrDefault("[UNK]", 1);
            int bosId = tokenizer.SpecialTokens.GetValueOrDefault("[BOS]", 2);
            int eosId = tokenizer.SpecialTokens.GetValueOrDefault("[EOS]", 3);
            int realVocabLimit = tokenizer.IdToBytes.Count;

            int[] ocrPromptIds = new[] { bosId }.Concat(tokenizer.EncodeNoPacket("Read text: ")).ToArray();
            int[] captionPromptIds = new[] { bosId }.Concat(tokenizer.EncodeNoPacket("Describe image: ")).ToArray();

            // 2. Инициализация Vulkan (FP16)
            using var vk = Vk.GetApi();
            var appInfo = new ApplicationInfo { SType = StructureType.ApplicationInfo, ApiVersion = Vk.Version12 };
            var createInfo = new InstanceCreateInfo { SType = StructureType.InstanceCreateInfo, PApplicationInfo = &appInfo };
            if (vk.CreateInstance(&createInfo, null, out var instance) != Result.Success)
                throw new Exception("Ошибка Vulkan Instance.");

            try
            {
                var devices = VulkanDeviceDiscovery.GetSupportedDevices(vk, instance);
                using var vDevice = new VirtualDevice(vk, devices, DataType.Float16);
                string kernelsDir = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "vulkan_kernels");
                var nn = new NnVkGlob(vDevice, kernelsDir);

                int rawVocabSize = Math.Max(tokenizer.VocabSize, tokenizer.VocabSize) + 128;
                int vocabSize = ((rawVocabSize + vDevice.DeviceCount - 1) / vDevice.DeviceCount) * vDevice.DeviceCount;

                int imageSize = 448;
                int patchSize = 16;
                /*
                 * using var model = new MonarchImageReadLanguageModel(
                    vDevice,
                    nn,
                    vocabSize: vocabSize,
                    imageSize: imageSize,
                    patchSize: patchSize,
                    dVision: 340,
                    visionHeads: 5,
                    numVisionLayers: 4,
                    dModel: 460,
                    numQHeads: 20,
                    numKvHeads: 4,
                    numDecoderLayers: 4,
                    dropout: 0.1f);
                 */
                // 3. Создаём MonarchImageReadLanguageModel (1-в-1 как при обучении Фазы 3)
                using var model = new MonarchImageReadLanguageModel(
                    vDevice,
                    nn,
                    vocabSize: vocabSize,
                    imageSize: imageSize,
                    patchSize: patchSize,
                    dVision: 340,
                    visionHeads: 5,
                    numVisionLayers: 4,
                    dModel: 460,
                    numQHeads: 20,
                    numKvHeads: 4,
                    numDecoderLayers: 4,
                    dropout: 0.0f);

                SafeTensorsSerializer.Load(weightsPath, model.Parameters());
                model.Eval();

                var rng = new Random(42);

                Console.WriteLine("\n" + new string('=', 80));
                Console.WriteLine("--> МУЛЬТИЗАДАЧНЫЙ ИНФЕРЕНС (OCR + CAPTION, 336x336, FP16)");
                Console.WriteLine(new string('=', 80));

                for (int idx = 0; idx < imagePaths.Length; idx++)
                {
                    string imgPath = imagePaths[idx];
                    Console.WriteLine($"\n[ФАЙЛ №{idx + 1}] {imgPath}");
                    if (!File.Exists(imgPath))
                    {
                        Console.WriteLine("  [ОШИБКА] Файл не найден.");
                        continue;
                    }

                    float[] patches = ImagePatchExtractor.ExtractPatchesFromFile(imgPath, imageSize, patchSize);

                    // Режим 1: Извлечение текста (OCR)
                    Console.WriteLine(new string('-', 60));
                    Console.WriteLine("[РЕЖИМ 1: РАСПОЗНАВАНИЕ ТЕКСТА (Read text:)]");
                    var (ocrText, ocrConf) = GenerateForPrompt(
                        model, tokenizer, patches, ocrPromptIds, padId, unkId, eosId, realVocabLimit,
                        maxNewTokens: 80, temperature: 0.3f, topK: 10, rng: rng);
                    Console.WriteLine($">>> {ocrText}");
                    Console.WriteLine($"Средняя уверенность: {ocrConf:F2}%");

                    // Режим 2: Описание изображения (Caption)
                    Console.WriteLine(new string('-', 60));
                    Console.WriteLine("[РЕЖИМ 2: ОПИСАНИЕ ИЗОБРАЖЕНИЯ (Describe image:)]");
                    var (capText, capConf) = GenerateForPrompt(
                        model, tokenizer, patches, captionPromptIds, padId, unkId, eosId, realVocabLimit,
                        maxNewTokens: 60, temperature: 0.5f, topK: 15, rng: rng);
                    Console.WriteLine($">>> {capText}");
                    Console.WriteLine($"Средняя уверенность: {capConf:F2}%");
                    Console.WriteLine(new string('=', 80));
                }

                JITProgramCache.ClearCache();
            }
            finally
            {
                vk.DestroyInstance(instance, null);
            }
        }

        private static (string Text, double AvgConfidence) GenerateForPrompt(
            MonarchImageReadLanguageModel model,
            HybridSeedTokenizer tokenizer,
            float[] patches,
            int[] promptIds,
            int padId,
            int unkId,
            int eosId,
            int realVocabLimit,
            int maxNewTokens,
            float temperature,
            int topK,
            Random rng)
        {
            var currentTextIds = new List<int>(promptIds);
            var generatedTokens = new List<int>();
            var confidences = new List<double>();

            for (int step = 0; step < maxNewTokens; step++)
            {
                var logits = model.Forward(patches, currentTextIds.ToArray(), batchSize: 1, seqLen: currentTextIds.Count);
                float[] allLogits = HostReturner.ToCpu(logits);
                int vocabSize = logits.Shape[^1];
                int totalLen = logits.Shape[1];
                int lastOffset = (totalLen - 1) * vocabSize;

                double[] scaledLogits = new double[realVocabLimit];
                for (int v = 0; v < realVocabLimit; v++)
                    scaledLogits[v] = allLogits[lastOffset + v] / temperature;

                scaledLogits[padId] = double.NegativeInfinity;
                scaledLogits[unkId] = double.NegativeInfinity;
                if (step < 3 && eosId < realVocabLimit)
                    scaledLogits[eosId] = double.NegativeInfinity;

                // Жёсткий запрет на повтор одного и того же токена подряд (включая пробел и 'A ')
                if (generatedTokens.Count > 0)
                {
                    int lastTok = generatedTokens[^1];
                    scaledLogits[lastTok] = double.NegativeInfinity;

                    foreach (int prevTok in generatedTokens.Distinct())
                    {
                        if (scaledLogits[prevTok] > 0) scaledLogits[prevTok] /= 1.35;
                        else scaledLogits[prevTok] *= 1.35;
                    }
                }
                // В GenerateForPrompt (MultimodalInferenceValidator.cs) — блокируем повтор биграмм (циклы из 2 токенов):
                if (generatedTokens.Count >= 2)
                {
                    int prevTok = generatedTokens[^1];
                    for (int i = 0; i < generatedTokens.Count - 1; i++)
                    {
                        if (generatedTokens[i] == prevTok)
                        {
                            int forbiddenNext = generatedTokens[i + 1];
                            if (forbiddenNext < realVocabLimit)
                                scaledLogits[forbiddenNext] = double.NegativeInfinity;
                        }
                    }
                }

                var topKCandidates = scaledLogits
                    .Select((val, i) => (Val: val, Idx: i))
                    .OrderByDescending(x => x.Val)
                    .Take(topK)
                    .ToArray();

                double[] probs = NonlinearAmplifierForward(
                    topKCandidates.Select(x => x.Val).ToArray(),
                    alpha: 1.2,
                    T: topK * 12.0);

                int sampledRel = SampleMultinomial(probs, rng);
                int nextTokenId = topKCandidates[sampledRel].Idx;
                double conf = probs[sampledRel] * 100.0;

                if (nextTokenId == eosId) break;

                generatedTokens.Add(nextTokenId);
                currentTextIds.Add(nextTokenId);
                confidences.Add(conf);
            }

            string resultText = tokenizer.Decode(generatedTokens).Trim();
            double avgConf = confidences.Count > 0 ? confidences.Average() : 0.0;
            return (resultText, avgConf);
        }

        private static double[] NonlinearAmplifierForward(double[] array, double alpha = 1.2, double T = 180.0)
        {
            int n = array.Length;
            double maxInput = array.Max();
            double[] u = new double[n];
            double sumU = 0.0;
            for (int j = 0; j < n; j++)
            {
                double w = alpha - Math.Pow(alpha, array[j] - maxInput);
                //Используйте код с осторожностью.
u[j] = 1.0 / (1.0 + w);
                sumU += u[j];
            }
            double[] v = new double[n];
            double maxV = (1.0 / alpha) / sumU;
            for (int j = 0; j < n; j++) v[j] = u[j] / sumU;
            double[] z = new double[n];
            double sumZ = 0.0;
            for (int j = 0; j < n; j++)
            {
                z[j] = Math.Exp((v[j] - maxV) * T) * (1.0 - v[j]);
                sumZ += z[j];
            }
            double[] res = new double[n];
            for (int i = 0; i < n; i++) res[i] = z[i] / sumZ;
            return res;
        }
        private static int SampleMultinomial(double[] probs, Random rng)
        {
            double r = rng.NextDouble(), cdf = 0.0;
            for (int i = 0; i < probs.Length; i++)
            {
                cdf += probs[i];
                if (r <= cdf) return i;
            }
            return probs.Length - 1;
        }
    }
}