using cstorchvk.compiler;
using cstorchvk.core;
using cstorchvk.io;
using cstorchvk.nn;
using cstorchvk.optim;
using cstorchvulkan.nn;
using Silk.NET.Vulkan;
using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading.Tasks;

namespace TrainImageToText
{
    public sealed record PreparedCaption(int[] TextIn, int[] Targets);
    public sealed record PreparedFileSample(string ImagePath, PreparedCaption[] Captions);

    internal static unsafe class Program
    {
        static void Main()
        {
            MultimodalTrainer.Program.Main2();
            return;
            string datasetDir = @"C:\LLModels\ImageToTextDatasets\flickr30k-images";
            string tokenizerPath = "flickr30k_bpe.json";
            string weightsPath = "m_vlm_flickr30k.safetensors";

            // 1. Загружаем список файлов и описаний из CSV
            var rawTrainSamples = Flickr30kCsvLoader.LoadSplit(datasetDir, targetSplit: "train");

            // 2. Компактный BPE-словарь на 1536 токенов
            var tokenizer = new CustomBPETokenizer(vocabSize: 1536, initDefaultCodeTokens: false);
            if (!File.Exists(tokenizerPath))
            {
                Console.WriteLine("Обучаем компактный BPE-словарь (1536) по описаниям Flickr30k...");
                var allCaptions = rawTrainSamples.SelectMany(s => s.Captions)
                    .Where(c => !string.IsNullOrWhiteSpace(c))
                    .ToList();
                var seedWords = CustomBPETokenizer.ExtractSeedWordsForText(string.Join("\n", allCaptions),300, minFreq: 15);
                tokenizer.AddPredefinedTokens(seedWords);
                tokenizer.Train(allCaptions, pct => Console.Write($"\rПрогресс BPE: {pct}%"));
                Console.WriteLine();
                tokenizer.SaveToJson(tokenizerPath);
            }
            else
            {
                tokenizer.LoadFromJson(tokenizerPath);
            }

            int padId = tokenizer.SpecialTokens["[PAD]"];
            int bosId = tokenizer.SpecialTokens["[BOS]"];
            int eosId = tokenizer.SpecialTokens["[EOS]"];

            int imageSize = 224;
            int patchSize = 16;
            int numVisualTokens = (imageSize / patchSize) * (imageSize / patchSize); // 196
            int[] promptIds = new[] { bosId }.Concat(tokenizer.EncodeNoPacket("Describe the image: ")).ToArray();

            // 3. Предварительная параллельная бинаризация всех 145 000 описаний в RAM
            Console.WriteLine("Предварительная токенизация описаний Flickr30k в RAM...");
            var swPrep = Stopwatch.StartNew();

            var trainSamples = PrepareDatasetParallel(
                rawTrainSamples, tokenizer, promptIds, numVisualTokens, padId, eosId);

            rawTrainSamples.Clear();
            GC.Collect();
            Console.WriteLine($"Подготовлено {trainSamples.Length} изображений за {swPrep.Elapsed.TotalSeconds:F2} сек.");

            // 4. Инициализация Vulkan (Float16)
            using var vk = Vk.GetApi();
            var appInfo = new ApplicationInfo { SType = StructureType.ApplicationInfo, ApiVersion = Vk.Version12 };
            var createInfo = new InstanceCreateInfo { SType = StructureType.InstanceCreateInfo, PApplicationInfo = &appInfo };
            if (vk.CreateInstance(&createInfo, null, out var instance) != Result.Success)
                throw new Exception("Ошибка Vulkan Instance.");

            try
            {
                var devices = VulkanDeviceDiscovery.GetSupportedDevices(vk, instance);
                var dataType = DataType.Float16;
                using var vDevice = new VirtualDevice(vk, devices, dataType);
                string kernelsDir = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "vulkan_kernels");
                var nn = new NnVkGlob(vDevice, kernelsDir);

                int rawVocabSize = Math.Max(tokenizer.InverseVocab.Count, tokenizer.VocabSize) + 256;
                int vocabSize = ((rawVocabSize + vDevice.DeviceCount - 1) / vDevice.DeviceCount) * vDevice.DeviceCount;

                // 5. Компактная MonarchImageReadLanguageModel (меньше риск переобучения, быстрее сходимость)
                using var model = new MonarchImageReadLanguageModel(
                    vDevice,
                    nn,
                    vocabSize: vocabSize,
                    imageSize: imageSize,
                    patchSize: patchSize,
                    dVision: 256,
                    visionHeads: 4,
                    numVisionLayers: 3,
                    dModel: 192,
                    numQHeads: 6,
                    numKvHeads: 2,
                    numDecoderLayers: 3,
                    dropout: 0.1f);

                if (File.Exists(weightsPath))
                {
                    Console.WriteLine($"Загружаем веса из {weightsPath}...");
                    SafeTensorsSerializer.Load(weightsPath, model.Parameters());
                }

                var allParams = model.Parameters();
                Console.WriteLine($"Всего обучаемых параметров: {allParams.Sum(p => (long)p.Size):N0}");

                float adamEps = dataType == DataType.Float16 ? 1e-4f : 1e-8f;
                int batchSize = 8;
                int gradAccumSteps = 1; // Обновляем веса каждые 8 картинок
                int totalEpochs = 2;
                int patchElemsPerImg = numVisualTokens * patchSize * patchSize * 3;

                var optimizer = new AdamW(vDevice, nn, allParams, lr: 3e-4f, weightDecay: 0.05f, eps: adamEps);
                optimizer.ZeroGrad();

                var rng = new Random(42);
                int[] imgIndices = Enumerable.Range(0, trainSamples.Length).ToArray();

                Console.WriteLine("\n" + new string('=', 65));
                Console.WriteLine("--> Старт обучения компактной Monarch-VLM на Flickr30k (Batch=8)");
                Console.WriteLine(new string('=', 65));

                model.Train();

                for (int epoch = 1; epoch <= totalEpochs; epoch++)
                {
                    ShuffleArray(imgIndices, rng);
                    double runningLoss = 0.0;
                    int validSteps = 0;
                    var sw = Stopwatch.StartNew();
                    int totalBatches = imgIndices.Length / batchSize;

                    for (int bIdx = 0; bIdx < totalBatches; bIdx++)
                    {
                        int baseIdx = bIdx * batchSize;
                        var batchCaps = new PreparedCaption[batchSize];
                        var batchPaths = new string[batchSize];
                        int maxTextLen = 0;

                        for (int b = 0; b < batchSize; b++)
                        {
                            var sample = trainSamples[imgIndices[baseIdx + b]];
                            var cap = sample.Captions[rng.Next(sample.Captions.Length)];
                            batchPaths[b] = sample.ImagePath;
                            batchCaps[b] = cap;
                            if (cap.TextIn.Length > maxTextLen) maxTextLen = cap.TextIn.Length;
                        }

                        // 1. Параллельно читаем и нарезаем 8 картинок с диска на CPU
                        float[] patchesBatch = new float[batchSize * patchElemsPerImg];
                        Parallel.For(0, batchSize, b =>
                        {
                            float[] singlePatches = ImagePatchExtractor.ExtractPatchesFromFile(batchPaths[b], imageSize, patchSize);
                            Array.Copy(singlePatches, 0, patchesBatch, b * patchElemsPerImg, patchElemsPerImg);
                        });

                        // 2. Собираем батч текстов и целей с выравниванием по maxTextLen
                        int totalSeqLen = numVisualTokens + maxTextLen;
                        int[] textInBatch = new int[batchSize * maxTextLen];
                        int[] targetsBatch = new int[batchSize * totalSeqLen];
                        Array.Fill(textInBatch, padId);
                        Array.Fill(targetsBatch, padId);

                        for (int b = 0; b < batchSize; b++)
                        {
                            var cap = batchCaps[b];
                            Array.Copy(cap.TextIn, 0, textInBatch, b * maxTextLen, cap.TextIn.Length);
                            Array.Copy(cap.Targets, 0, targetsBatch, b * totalSeqLen, cap.Targets.Length);
                        }

                        // 3. Forward + CrossEntropyLoss (или NASoftmaxCrossEntropyLoss) + Backward
                        var logits = model.Forward(patchesBatch, textInBatch, batchSize, maxTextLen);
                        using var loss = nn.CrossEntropyLoss(
                            logits, targetsBatch, padId: padId, gradAccumSteps: gradAccumSteps);

                        float lossVal = HostReturner.ToCpu(loss).First();
                        if (!float.IsNaN(lossVal) && !float.IsInfinity(lossVal))
                        {
                            runningLoss += lossVal;
                            validSteps++;
                        }

                        AutoGrad.Backward(loss, nn);

                        if ((bIdx + 1) % gradAccumSteps == 0)
                        {
                            var (_, isValid) = nn.UnscaleAndClipGradNorm(allParams, maxNorm: 1.0f, lossScale: 1.0f);
                            if (isValid) optimizer.Step();
                            optimizer.ZeroGrad();
                        }

                        if ((bIdx + 1) % 50 == 0 && validSteps > 0) // Каждые 400 картинок
                        {
                            double imgPerSec = (50.0 * batchSize) / Math.Max(sw.Elapsed.TotalSeconds, 1e-6);
                            Console.WriteLine($"[Эпоха {epoch}/{totalEpochs}] Картинок {(bIdx + 1) * batchSize}/{totalBatches * batchSize} | " +
                                              $"Loss: {runningLoss / validSteps:F4} | {imgPerSec:F2} img/s");
                            runningLoss = 0.0;
                           // Используйте код с осторожностью.
validSteps = 0;
                            sw.Restart();
                            SafeTensorsSerializer.Save(weightsPath, allParams, saveAsFloat16: true);
                        }
                    }
                    SafeTensorsSerializer.Save(weightsPath, allParams, saveAsFloat16: true);
                    Console.WriteLine($"--> Эпоха {epoch}/{totalEpochs} завершена. Чекпоинт сохранён в {weightsPath}.\n");
                }
                JITProgramCache.ClearCache();
            }
            finally
            {
                vk.DestroyInstance(instance, null);
            }
        }
        private static PreparedFileSample[] PrepareDatasetParallel(
        List<FileImageCaptionSample> rawSamples,
        CustomBPETokenizer tokenizer,
        int[] promptIds,
        int numVisualTokens,
        int padId,
        int eosId)
        {
            var result = new PreparedFileSample[rawSamples.Count];
            Parallel.For(0, rawSamples.Count, i =>
            {
                var raw = rawSamples[i];
                var preparedCaps = new List<PreparedCaption>(raw.Captions.Length);
                for (int c = 0; c < raw.Captions.Length; c++)
                {
                    string cap = raw.Captions[c];
                    if (string.IsNullOrWhiteSpace(cap)) continue;
                    int[] encoded = tokenizer.EncodeNoPacket(cap);
                    int ansLen = encoded.Length + 1;
                    int[] answerIds = new int[ansLen];
                    Array.Copy(encoded, 0, answerIds, 0, encoded.Length);
                    answerIds[^1] = eosId;
                    int textInLen = promptIds.Length + ansLen - 1;
                    int[] textIn = new int[textInLen];
                    Array.Copy(promptIds, 0, textIn, 0, promptIds.Length);
                    Array.Copy(answerIds, 0, textIn, promptIds.Length, ansLen - 1);
                    int[] targets = new int[numVisualTokens + textInLen];
                    Array.Fill(targets, padId);
                    Array.Copy(answerIds, 0, targets, numVisualTokens + promptIds.Length - 1, ansLen);
                    preparedCaps.Add(new PreparedCaption(textIn, targets));
                }
                result[i] = new PreparedFileSample(raw.ImagePath, preparedCaps.ToArray());
            });
            return result;
        }
        private static void ShuffleArray(int[] array, Random rng)
        {
            for (int i = array.Length - 1; i > 0; i--)
            {
                int j = rng.Next(i + 1);
                (array[i], array[j]) = (array[j], array[i]);
            }
        }
    }
}