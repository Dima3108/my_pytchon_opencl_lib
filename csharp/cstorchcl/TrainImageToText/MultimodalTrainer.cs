using cstorchvk.compiler;
using cstorchvk.core;
using cstorchvk.io;
using cstorchvk.nn;
using cstorchvk.optim;
using cstorchvulkan.nn;
using Silk.NET.Core.Native;
using Silk.NET.Vulkan;
using Silk.NET.Vulkan.Extensions.EXT;
using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;

namespace MultimodalTrainer
{
    public sealed record PreparedGpuBatch(
        float[] PatchesBatch,
        int[] TextInBatch,
        int[] TargetsBatch,
        int CurBatch,
        int MaxTextLen
    );

    public sealed record TrainProgressLog(
        int Epoch,
        long ProcessedRows,
        int BatchIndex,
        double LastLoss,
        DateTime UpdatedAt
    );

    public static unsafe class Program
    {
        static uint DebugCallback(
            DebugUtilsMessageSeverityFlagsEXT severity,
            DebugUtilsMessageTypeFlagsEXT types,
            DebugUtilsMessengerCallbackDataEXT* pCallbackData,
            void* pUserData)
        {
            return Vk.False;
        }

        public static void Main2()
        {
            string manifestsDir = @"C:\LLModels\ImageToTextDatasets\manifests";
            string binDatasetPath = Path.Combine(manifestsDir, "final_dataset_v2.bin");
            string tokenizerPath = Path.Combine(manifestsDir, "multimodal_HYBSPEED.json");
            string weightsPath = Path.Combine(manifestsDir, "multimodal_vlm_v2.safetensors");
            string trainLogPath = Path.Combine(manifestsDir, "log_train.json");

            if (!File.Exists(binDatasetPath) || !File.Exists(tokenizerPath))
                throw new FileNotFoundException("Не найдены final_dataset.bin или multimodal_bpe.json.");

            // 1. Загружаем словарь (из него нужен только padId и размер словаря)
            var tokenizer = new HybridSeedTokenizer();
            tokenizer.LoadFromJson(tokenizerPath);
            int padId = tokenizer.SpecialTokens["[PAD]"];

            // 2. Открываем бинарный датасет и считываем его параметры из заголовка
            using var binReader = new BinaryDatasetReader(binDatasetPath);
            int imageSize = binReader.ImageSize; // 448
            int patchSize = binReader.PatchSize; // 16
            Console.WriteLine($"Открыт бинарный датасет: {binReader.TotalRecords:N0} записей ({imageSize}x{imageSize}, патч {patchSize})");

            // 3. Инициализация Vulkan (Float16)
            using var vk = Vk.GetApi();
            var appInfo = new ApplicationInfo
            {
                SType = StructureType.ApplicationInfo,
                ApiVersion = Vk.Version12
            };

            var createInfo = new InstanceCreateInfo
            {
                SType = StructureType.InstanceCreateInfo,
                PApplicationInfo = &appInfo
            };

#if DEBUG
            string[] validationLayers = { "VK_LAYER_KHRONOS_validation" };
            string[] extensions = { ExtDebugUtils.ExtensionName };

            var debugCreateInfo = new DebugUtilsMessengerCreateInfoEXT
            {
                SType = StructureType.DebugUtilsMessengerCreateInfoExt,
                MessageSeverity = DebugUtilsMessageSeverityFlagsEXT.ErrorBitExt |
                                 DebugUtilsMessageSeverityFlagsEXT.WarningBitExt,
                MessageType = DebugUtilsMessageTypeFlagsEXT.GeneralBitExt |
                             DebugUtilsMessageTypeFlagsEXT.ValidationBitExt |
                             DebugUtilsMessageTypeFlagsEXT.PerformanceBitExt,
                PfnUserCallback = (DebugUtilsMessengerCallbackFunctionEXT)DebugCallback
            };

            createInfo.EnabledLayerCount = (uint)validationLayers.Length;
            createInfo.PpEnabledLayerNames = (byte**)SilkMarshal.StringArrayToPtr(validationLayers);
            createInfo.EnabledExtensionCount = (uint)extensions.Length;
            createInfo.PpEnabledExtensionNames = (byte**)SilkMarshal.StringArrayToPtr(extensions);
            createInfo.PNext = &debugCreateInfo;
#endif
            if (vk.CreateInstance(&createInfo, null, out var instance) != Result.Success)
                throw new Exception("Ошибка Vulkan Instance.");

#if DEBUG
            SilkMarshal.Free((nint)createInfo.PpEnabledLayerNames);
            SilkMarshal.Free((nint)createInfo.PpEnabledExtensionNames);

            if (!vk.TryGetInstanceExtension(instance, out ExtDebugUtils debugUtils))
                throw new Exception("Не удалось загрузить VK_EXT_debug_utils.");

            debugUtils.CreateDebugUtilsMessenger(instance, &debugCreateInfo, null, out var debugMessenger);
#endif
            try
            {
                var devices = VulkanDeviceDiscovery.GetSupportedDevices(vk, instance);
                var dataType = DataType.Float16;
                using var vDevice = new VirtualDevice(vk, devices, dataType);
                string kernelsDir = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "vulkan_kernels");
                var nn = new NnVkGlob(vDevice, kernelsDir);

                int rawVocabSize = Math.Max(tokenizer.VocabSize, tokenizer.VocabSize) + 128;
                int vocabSize = ((rawVocabSize + vDevice.DeviceCount - 1) / vDevice.DeviceCount) * vDevice.DeviceCount;

                // 4. Создаём MonarchImageReadLanguageModel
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
                    dropout: 0.1f);

                int numVisualTokens = model.NumVisualTokens; // 196 после PixelUnshuffle 2x2

                if (File.Exists(weightsPath))
                {
                    Console.WriteLine($"Загружаем чекпоинт из {weightsPath}...");
                    SafeTensorsSerializer.Load(weightsPath, model.Parameters());
                }

                var allParams = model.Parameters();
                Console.WriteLine($"Параметров модели: {allParams.Sum(p => (long)p.Size):N0} | Визуальных токенов: {numVisualTokens}");

                // Гиперпараметры обучения
                float adamEps = dataType == DataType.Float16 ? 1e-4f : 1e-8f;
                int batchSize = 2;
                int gradAccumSteps = 1;
                int maxAnswerTokens = 256;
                int totalEpochs = 1;

                var optimizer = new AdamW(vDevice, nn, allParams, lr: 2.5e-4f, weightDecay: 0.05f, eps: adamEps);
                optimizer.ZeroGrad();

                // 5. Восстановление позиции через мгновенный SeekToRecord
                int startEpoch = 1;
                long skipRowsInStartEpoch = 0;
                int startBatchIndex = 0;

                if (File.Exists(trainLogPath) && File.Exists(weightsPath))
                {
                    try
                    {
                        var savedLog = JsonSerializer.Deserialize<TrainProgressLog>(File.ReadAllText(trainLogPath, Encoding.UTF8));
                        if (savedLog != null)
                        {
                            startEpoch = Math.Max(1, savedLog.Epoch);
                            skipRowsInStartEpoch = Math.Max(0, savedLog.ProcessedRows);
                            startBatchIndex = Math.Max(0, savedLog.BatchIndex);
                            Console.WriteLine($"Восстановление из log_train.json: Эпоха {startEpoch}, запись #{skipRowsInStartEpoch} (батч #{startBatchIndex})...");
                        }
                    }
                    catch
                    {
                        Console.WriteLine("[WARN] Не удалось прочитать log_train.json, начинаем с 0-й записи.");
                    }
                }

                Console.WriteLine("\n" + new string('=', 70));
                Console.WriteLine($"--> ФАЗА 3: Бинарное буферизованное обучение ({imageSize}x{imageSize}, FP16)");
                Console.WriteLine(new string('=', 70));

                model.Train();

                for (int epoch = startEpoch; epoch <= totalEpochs; epoch++)
                {
                    long startOffsetRecord = (epoch == startEpoch) ? skipRowsInStartEpoch : 0;
                    binReader.SeekToRecord(startOffsetRecord);

                    double runningLoss = 0.0;
                    int validSteps = 0;
                    long processedRows = startOffsetRecord;
                    int batchIndex = (epoch == startEpoch) ? startBatchIndex : 0;
                    var sw = Stopwatch.StartNew();

                    // Фоновое чтение и подготовка первого батча из .bin
                    Task<PreparedGpuBatch?> nextBatchTask = Task.Run(() =>
                        binReader.ReadNextBatch(batchSize, maxAnswerTokens, numVisualTokens, padId));

                    while (true)
                    {
                        PreparedGpuBatch? currentBatch = nextBatchTask.GetAwaiter().GetResult();
                        if (currentBatch == null) break;

                        // Пока GPU считает currentBatch, CPU в фоне читает и распаковывает следующий батч
                        nextBatchTask = Task.Run(() =>
                            binReader.ReadNextBatch(batchSize, maxAnswerTokens, numVisualTokens, padId));

                        var logits = model.Forward(
                            currentBatch.PatchesBatch,
                            currentBatch.TextInBatch,
                            currentBatch.CurBatch,
                            currentBatch.MaxTextLen);

                        using var loss = nn.NASoftmaxCrossEntropyLoss(
                            logits,
currentBatch.TargetsBatch,
padId: padId,
gradAccumSteps: gradAccumSteps,
k: 4.3f,
batch_size: batchSize);
                        float lossVal = HostReturner.ToCpu(loss).First();
                        if (!float.IsNaN(lossVal) && !float.IsInfinity(lossVal))
                        {
                            runningLoss += lossVal;
                            validSteps++;
                        }
                        AutoGrad.Backward(loss, nn);
                        batchIndex++;
                        processedRows += currentBatch.CurBatch;
                        if (batchIndex % gradAccumSteps == 0)
                        {
                            var (_, isValid) = nn.UnscaleAndClipGradNorm(allParams, maxNorm: 1.0f, lossScale: 4.0f);
                            if (isValid) optimizer.Step();
                            optimizer.ZeroGrad();
                        }
                        // Автосохранение весов и обновление log_train.json каждые 100 батчей
                        if (batchIndex % 100 == 0 && validSteps > 0)
                        {
                            double avgLoss = runningLoss / validSteps;
                            double speed = (100.0 * batchSize) / Math.Max(sw.Elapsed.TotalSeconds, 1e-6);
                            Console.WriteLine($"[Эпоха {epoch}/{totalEpochs}] Строк {processedRows}/{binReader.TotalRecords} | " +
                            $"Loss: {avgLoss:F4} | {speed:F2} img/s");
                            runningLoss = 0.0;
                            validSteps = 0;
                            sw.Restart();
                            SafeTensorsSerializer.Save(weightsPath, allParams, saveAsFloat16: true);
                            SaveTrainLog(trainLogPath, new TrainProgressLog(epoch, processedRows, batchIndex, avgLoss, DateTime.Now));
                        }
                    }
                    SafeTensorsSerializer.Save(weightsPath, allParams, saveAsFloat16: true);
                    SaveTrainLog(trainLogPath, new TrainProgressLog(epoch + 1, 0, 0, 0.0, DateTime.Now));
                    Console.WriteLine($"--> Эпоха {epoch}/{totalEpochs} завершена! Веса и log_train.json сохранены.");
                }
                JITProgramCache.ClearCache();
            }
            finally
            {
#if DEBUG
debugUtils.DestroyDebugUtilsMessenger(instance, debugMessenger, null);
#endif
                vk.DestroyInstance(instance, null);
            }
        }
        private static void SaveTrainLog(string logPath, TrainProgressLog logData)
        {
            string tmpPath = logPath + ".tmp";
            string json = JsonSerializer.Serialize(logData, new JsonSerializerOptions { WriteIndented = true });
            File.WriteAllText(tmpPath, json, Encoding.UTF8);
            File.Move(tmpPath, logPath, overwrite: true);
        }
    }
}