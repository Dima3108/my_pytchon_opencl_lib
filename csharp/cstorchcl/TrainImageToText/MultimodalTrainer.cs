using cstorchvk.compiler;
using cstorchvk.core;
using cstorchvk.io;
using cstorchvk.nn;
using cstorchvk.optim;
using cstorchvulkan.nn;
using Silk.NET.Vulkan;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using Buffer = System.Buffer;
namespace MultimodalTrainer
{
    public sealed record FinalDatasetRow(
        string ImageBase64,
        string TokensBase64,
        string TaskType // "ocr" или "caption"
    );

    public static unsafe class Program
    {
      public  static void Main2()
        {
            string manifestsDir = @"C:\LLModels\ImageToTextDatasets\manifests";
            string datasetPath = Path.Combine(manifestsDir, "final_dataset.jsonl");
            string tokenizerPath = Path.Combine(manifestsDir, "multimodal_bpe.json");
            string weightsPath = Path.Combine(manifestsDir, "multimodal_vlm_v1.safetensors");

            if (!File.Exists(datasetPath) || !File.Exists(tokenizerPath))
                throw new FileNotFoundException("Не найдены final_dataset.jsonl или multimodal_bpe.json.");

            // 1. Загружаем обученный двуязычный BPE-словарь
            var tokenizer = new CustomBPETokenizer();
            tokenizer.LoadFromJson(tokenizerPath);

            int padId = tokenizer.SpecialTokens["[PAD]"];
            int bosId = tokenizer.SpecialTokens["[BOS]"];

            // Раздельные промпт-команды для переключения режима работы модели
            int[] ocrPromptIds = new[] { bosId }.Concat(tokenizer.EncodeNoPacket("Read text: ")).ToArray();
            int[] captionPromptIds = new[] { bosId }.Concat(tokenizer.EncodeNoPacket("Describe image: ")).ToArray();

            // 2. Инициализация Vulkan (Float16)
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

                int rawVocabSize = Math.Max(tokenizer.InverseVocab.Count, tokenizer.VocabSize) + 128;
                int vocabSize = ((rawVocabSize + vDevice.DeviceCount - 1) / vDevice.DeviceCount) * vDevice.DeviceCount;

                // Разрешение 336x336 (сетка 21x21 = 441 визуальный токен): баланс между читаемостью текста и 6 ГБ VRAM
                int imageSize = 336;
                int patchSize = 16;
                int numVisualTokens = (imageSize / patchSize) * (imageSize / patchSize); // 441
                int patchElemsPerImg = numVisualTokens * patchSize * patchSize * 3;     // 441 * 768 = 338 688

                // 3. Создаём MonarchImageReadLanguageModel
                using var model = new MonarchImageReadLanguageModel(
                    vDevice,
                    nn,
                    vocabSize: vocabSize,
                    imageSize: imageSize,
                    patchSize: patchSize,
                    dVision: 256,
                    visionHeads: 4,
                    numVisionLayers: 3,
                    dModel: 256,
                    numQHeads: 8,
                    numKvHeads: 2,
                    numDecoderLayers: 4,
                    dropout: 0.1f);

                if (File.Exists(weightsPath))
                {
                    Console.WriteLine($"Загружаем чекпоинт из {weightsPath}...");
                    SafeTensorsSerializer.Load(weightsPath, model.Parameters());
                }

                var allParams = model.Parameters();
                Console.WriteLine($"Параметров модели: {allParams.Sum(p => (long)p.Size):N0} | Визуальных токенов: {numVisualTokens}");

                float adamEps = dataType == DataType.Float16 ? 1e-4f : 1e-8f;
                int batchSize = 4;
                int gradAccumSteps = 2; // Эффективный батч = 8 примеров
                int maxAnswerTokens = 256; // Ограничение длины ответа для защиты 6 ГБ VRAM
                int totalEpochs = 1;

                var optimizer = new AdamW(vDevice, nn, allParams, lr: 2.5e-4f, weightDecay: 0.05f, eps: adamEps);
                optimizer.ZeroGrad();

                Console.WriteLine("\n" + new string('=', 70));
                Console.WriteLine("--> ФАЗА 3: Потоковое мультизадачное обучение (OCR + Caption, 336x336, FP16)");
                Console.WriteLine(new string('=', 70));

                model.Train();

                for (int epoch = 1; epoch <= totalEpochs; epoch++)
                {
                    using var streamReader = new StreamReader(datasetPath, Encoding.UTF8, detectEncodingFromByteOrderMarks: true, bufferSize: 1024 * 1024);

                    double runningLoss = 0.0;
                    int validSteps = 0;
                    long processedRows = 0;
                    int batchIndex = 0;
                    var sw = Stopwatch.StartNew();

                    while (!streamReader.EndOfStream)
                    {
                        // 1. Потоково читаем пачку из batchSize (4) строк JSONL с диска
                        var rawBatch = new List<FinalDatasetRow>(batchSize);
                        while (rawBatch.Count < batchSize && !streamReader.EndOfStream)
                        {
                            string? line = streamReader.ReadLine();
                            if (string.IsNullOrWhiteSpace(line)) continue;
                            try
                            {
                                var row = JsonSerializer.Deserialize<FinalDatasetRow>(line);
                                if (row != null && !string.IsNullOrEmpty(row.ImageBase64) && !string.IsNullOrEmpty(row.TokensBase64))
                                    rawBatch.Add(row);
                            }
                            catch { }
                        }

                        if (rawBatch.Count == 0) break;
                        int curBatch = rawBatch.Count;

                        // 2. Параллельно на CPU декодируем Base64 картинки в патчи и Base64 токены в int[]
                        float[] patchesBatch = new float[curBatch * patchElemsPerImg];
                        var textInList = new int[curBatch][];
                        var targetsList = new int[curBatch][];
                        int maxTextLen = 0;

                        Parallel.For(0, curBatch, b =>
                        {
                            var item = rawBatch[b];

                            // Декодируем картинку
                            byte[] imgBytes = Convert.FromBase64String(item.ImageBase64);
                            float[] singlePatches = ImagePatchExtractor.ExtractPatchesFromBytes(imgBytes, imageSize, patchSize);
                            Array.Copy(singlePatches, 0, patchesBatch, b * patchElemsPerImg, patchElemsPerImg);

                            // Декодируем бинаризованные int[] токены ответа
                            byte[] tokBytes = Convert.FromBase64String(item.TokensBase64);
                            int tokCount = Math.Min(tokBytes.Length / sizeof(int), maxAnswerTokens);
                            int[] answerIds = new int[tokCount];
                            Buffer.BlockCopy(tokBytes, 0, answerIds, 0, tokCount * sizeof(int));

                            // Выбираем промпт в зависимости от типа задачи ("ocr" или "caption")
                            int[] prompt = item.TaskType.Equals("ocr", StringComparison.OrdinalIgnoreCase)
                                ? ocrPromptIds
                                : captionPromptIds;

                            int textInLen = prompt.Length + Math.Max(0, answerIds.Length - 1);
                            int[] textIn = new int[textInLen];
                            Array.Copy(prompt, 0, textIn, 0, prompt.Length);
                            if (answerIds.Length > 1)
                                Array.Copy(answerIds, 0, textIn, prompt.Length, answerIds.Length - 1);

                            int[] targets = new int[numVisualTokens + textInLen];
                            Array.Fill(targets, padId);
                            Array.Copy(answerIds, 0, targets, numVisualTokens + prompt.Length - 1, answerIds.Length);

                            textInList[b] = textIn;
                            targetsList[b] = targets;
                        });

                        for (int b = 0; b < curBatch; b++)
                            if (textInList[b].Length > maxTextLen) maxTextLen = textInList[b].Length;

                        // 3. Выравниваем батч по maxTextLen с помощью padId
                        int totalSeqLen = numVisualTokens + maxTextLen;
                        int[] textInBatch = new int[curBatch * maxTextLen];
                        int[] targetsBatch = new int[curBatch * totalSeqLen];
                        Array.Fill(textInBatch, padId);
                        Array.Fill(targetsBatch, padId);

                        for (int b = 0; b < curBatch; b++)
                        {
                            Array.Copy(textInList[b], 0, textInBatch, b * maxTextLen, textInList[b].Length);
                            Array.Copy(targetsList[b], 0, targetsBatch, b * totalSeqLen, targetsList[b].Length);
                        }

                        //Используйте код с осторожностью.
// 4. Прямой и обратный проход на GPU (CrossEntropyLoss или NASoftmaxCrossEntropyLoss)
var logits = model.Forward(patchesBatch, textInBatch, curBatch, maxTextLen);
                        using var loss = nn.CrossEntropyLoss(
                        logits, targetsBatch, padId: padId, gradAccumSteps: gradAccumSteps);
                        float lossVal = HostReturner.ToCpu(loss).First();
                        if (!float.IsNaN(lossVal) && !float.IsInfinity(lossVal))
                        {
                            runningLoss += lossVal;
                            validSteps++;
                        }
                        AutoGrad.Backward(loss, nn);
                        batchIndex++;
                        processedRows += curBatch;
                        if (batchIndex % gradAccumSteps == 0)
                        {
                            var (_, isValid) = nn.UnscaleAndClipGradNorm(allParams, maxNorm: 1.0f, lossScale: 1.0f);
                            if (isValid) optimizer.Step();
                            optimizer.ZeroGrad();
                        }
                        // Вывод прогресса и автосохранение каждые 400 примеров (100 батчей по 4)
                        if (batchIndex % 100 == 0 && validSteps > 0)
                        {
                            double speed = (100.0 * batchSize) / Math.Max(sw.Elapsed.TotalSeconds, 1e-6);
                            Console.WriteLine($"[Эпоха {epoch}/{totalEpochs}] Строк {processedRows} | " +
                            $"Loss: {runningLoss / validSteps:F4} | {speed:F2} img/s");
                            runningLoss = 0.0;
                            validSteps = 0;
                            sw.Restart();
                            SafeTensorsSerializer.Save(weightsPath, allParams, saveAsFloat16: true);
                        }
                    }
                    SafeTensorsSerializer.Save(weightsPath, allParams, saveAsFloat16: true);
                    Console.WriteLine($"--> Эпоха {epoch}/{totalEpochs} завершена! Веса сохранены в {weightsPath}.");
                }
                JITProgramCache.ClearCache();
            }
            finally
            {
                vk.DestroyInstance(instance, null);
            }
        }
    }
}