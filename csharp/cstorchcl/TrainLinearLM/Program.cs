using cstorchvk.compiler;
using cstorchvk.core;
using cstorchvk.io;
using cstorchvk.nn;
using cstorchvk.optim;
using Silk.NET.Vulkan;
using System;
using System.Collections.Generic;
using System.ComponentModel.DataAnnotations;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;

namespace cstorchvk.examples
{
    public class TrainLogState
    {
        public int current_iteration { get; set; } = 0;
        public int best_iteration { get; set; } = 0;
        public float best_loss { get; set; } = float.PositiveInfinity;
    }
    public class Program
    {
        static void Main(string[] args) => LinearLLMTrainer.TrainModel();
    }
    public static unsafe class LinearLLMTrainer
    {
        public static void TrainModel(int saveEverySteps = 2000)
        {
            Console.WriteLine(new string('=', 60));
            Console.WriteLine("--> Запуск процесса обучения ГЛУБОКОЙ линейной LLM на Vulkan...");
            Console.WriteLine(new string('=', 60));

            // 1. Настройки конфигурации
            int batchSize = 4;
            int maxLength = 60;
            int dModel = 300;
            int dState = 50;
            int numLayers = 12;
            float dropout = 0.1f;
            float learningRate = 4e-4f;
            float weightDecay = 0.08f;
            int epochs = 1;
            int gradAccumSteps = 4;

            string jsonPath = @"C:\LLModels\MyModel\tokenizer_config.json";
            string binPath = @"C:\LLModels\Gemma4_E2B\train.bin";
            string logFile = "train_log_mysnrmax.json";
            string currWeightsPath = "currentnaweight.safetensors";
            string bestWeightsPath = "bestnaweight.safetensors";
#if DEBUG
            if (File.Exists(logFile))
            {
                 File.Delete(logFile);
            }
#endif
            var dataType =cstorchvk.core. DataType.Float16;
            float lossScale = dataType == cstorchvk.core.DataType.Float16 ? 1f : 128.0f;
            float adamEps = dataType == cstorchvk.core.DataType.Float16 ? 1e-4f : 1e-8f;
            // 2. Инициализация Vulkan и VirtualDevice
            using var vk = Vk.GetApi();
            var appInfo = new ApplicationInfo { SType = StructureType.ApplicationInfo, ApiVersion = Vk.Version12 };
            var createInfo = new InstanceCreateInfo { SType = StructureType.InstanceCreateInfo, PApplicationInfo = &appInfo };

            if (vk.CreateInstance(&createInfo, null, out var instance) != Result.Success)
                throw new Exception("Ошибка инициализации Vulkan Instance.");

            try
            {
                var devices = VulkanDeviceDiscovery.GetSupportedDevices(vk, instance);
                Console.WriteLine($"Активных GPU в VirtualDevice: {devices.Count}");
                for (int i = 0; i < devices.Count; i++)
                    Console.WriteLine($"  [{i}] {devices[i].Name}");

                // Можно переключить на DataType.Float16 для ускорения на Tensor Cores RTX 2060
                using var vDevice = new VirtualDevice(vk, devices, dataType);
                string kernelsDir = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "vulkan_kernels");
                var nn = new NnVkGlob(vDevice, kernelsDir);

                // 3. Загрузка токенизатора
                var tokenizer = new CustomBPETokenizer();
                tokenizer.LoadFromJson(jsonPath);
                int padId = tokenizer.SpecialTokens["[PAD]"];

                int rawVocabSize = Math.Max(tokenizer.InverseVocab.Count, tokenizer.VocabSize) + 256;
                // Выравниваем vocabSize до кратного DeviceCount для корректного шардирования TiedLinear
                int vocabSize = ((rawVocabSize + vDevice.DeviceCount - 1) / vDevice.DeviceCount) * vDevice.DeviceCount;

                // 4. Подготовка бинарного датасета
                using var dataset = new SuperFastBinaryDataset(binPath, maxLength, batchSize);
                Console.WriteLine($"Всего шагов в эпохе: {dataset.NumStepsPerEpoch}");

                // 5. Инициализация модели и оптимизатора
                using var model = new LinearLanguageModel(vDevice, nn, vocabSize, dModel, dState, numLayers, dropout);
                Console.WriteLine($"EmbW max = {HostReturner.ToCpu(model.InputLayer.TokenEmbeddings.Weight).Max(MathF.Abs)}");
                var allParams = model.Parameters();
                var optimizer = new AdamW(vDevice, nn, allParams, lr: learningRate, weightDecay: weightDecay, eps: adamEps);

                // 6. Возобновление обучения из лога и чекпоинта
                int globalStep = 0;
                int bestStep = 0;
                float bestLoss = float.PositiveInfinity;
                int startBatchIdx = 0;

                if (File.Exists(logFile))
                {
                    try
                    {
                        var logData = JsonSerializer.Deserialize<TrainLogState>(File.ReadAllText(logFile, Encoding.UTF8));
                        if (logData != null)
                        {
                            globalStep = logData.current_iteration;
                            bestStep = logData.best_iteration;
                            bestLoss = logData.best_loss;
                        }

                        if (File.Exists(currWeightsPath) && dataset.NumStepsPerEpoch > 0)
                        {
                            SafeTensorsSerializer.Load(currWeightsPath, allParams);
                            startBatchIdx = globalStep % dataset.NumStepsPerEpoch;
                            Console.WriteLine($"--> [СВЕРТКА] Возобновляем с итерации {globalStep}, батч {startBatchIdx}, лучший Loss {bestLoss:F4} (на шаге {bestStep})");
                        }
                    }
                    catch (Exception ex)
                    {
                        Console.WriteLine($"--> Предупреждение при чтении лога: {ex.Message}. Начинаем сначала.");
                    }
                }

                Console.WriteLine("\n--> Начало эпохи обучения глубокой сети...");
                model.Train();

                double totalLoss = 0.0;
                int batchCount = globalStep;


                var sw = Stopwatch.StartNew();
                int stepsSinceLastLog = 0;

                for (int epoch = 0; epoch < epochs; epoch++)
                {
                    // Инициализация сквозной памяти перед началом цикла батчей
                    VirtualBuffer?[]? hiddenStates = null;
                    optimizer.ZeroGrad();
                    //  globalStep = 0;
                    for (int batchIdx = 0; batchIdx < dataset.NumStepsPerEpoch; batchIdx++)
                    {
                        if (batchIdx < startBatchIdx && globalStep > 0)
                            continue;

                        if (batchIdx == 0)
                            hiddenStates = null;

                        var (batchX, batchY) = dataset.GetBatch(batchIdx);

                        // Forward pass: модель сама обновляет hiddenStates на GPU без сохранения графа во времени (TBPTT)
                        var logits = model.Forward(batchX, new[] { batchSize, maxLength }, ref hiddenStates);

                        // Кастомный NASoftmax (alpha=1.2, K=0.7) + NLLLoss в одном ядре с учетом gradAccumSteps
                        using var loss = nn.NASoftmaxCrossEntropyLoss(
                            logits,
                            batchY,
                            alpha: 1.2f,
                            k: 0.8f,
                            padId: padId,
                            gradAccumSteps: gradAccumSteps,
                             lossScale: lossScale,
                            layerId: "na_ce");

                        float rawLossVal = HostReturner.ToCpu(loss).First();
                        float scaledLossVal = rawLossVal / gradAccumSteps;
                        totalLoss += scaledLossVal;

                        // Backward pass (градиенты накапливаются в param.Grad)
                        AutoGrad.Backward(loss, nn);

                        globalStep++;
                        batchCount++;
                        stepsSinceLastLog++;

                        // Шаг оптимизатора выполняется раз в gradAccumSteps
                        if (globalStep % gradAccumSteps == 0)
                        {
                            var (gradNorm, isValid) = nn.UnscaleAndClipGradNorm(allParams, maxNorm: 1.0f, lossScale: lossScale);
                            if (isValid)
                            {
                                optimizer.Step();
                            }
                            else
                            {
                             //   Console.WriteLine($"[WARN] Переполнение градиентов на шаге {globalStep} (norm={gradNorm}), шаг пропущен.");
                            }
                            optimizer.ZeroGrad();
                        }

                        // Фиксация лучшего значения ошибки (Best Weights)
                        if (scaledLossVal < bestLoss)
                        {
                            bestLoss = scaledLossVal;
                            bestStep = globalStep;
                            SafeTensorsSerializer.Save(bestWeightsPath, allParams, saveAsFloat16: dataType==core.DataType.Float16);
                            SaveLog(logFile, globalStep, bestStep, bestLoss);
                            Console.WriteLine($"--> [РЕКОРД] Шаг {globalStep} | Новый минимальный Loss: {bestLoss:F4}. Сохранено в {bestWeightsPath}");
                        }
                        if((globalStep+1)%150==0)
                        {
                            Console.WriteLine($"-->  Шаг {globalStep} |  Loss: {scaledLossVal:F4}. ");
                        }
                        if (globalStep == 1)
                        {
                            float dLogitsMax = HostReturner.ToCpu(logits.Grad!).Max(MathF.Abs);
                            float dEmbMax = HostReturner.ToCpu(model.InputLayer.TokenEmbeddings.Weight.Grad!).Max(MathF.Abs);
                            float dSsmWMax = HostReturner.ToCpu(model.Layers[0].Memory.GateProj.Weight.Grad!).Max(MathF.Abs);
                            Console.WriteLine($"[DEBUG GRAD] dLogits={dLogitsMax:E3}, dSsmGateW={dSsmWMax:E3}, dEmbW={dEmbMax:E3}");
                            // Console.WriteLine($"gradOut={HostReturner.ToCpu(gradOutput).Max(MathF.Abs):E3}, gradX={HostReturner.ToCpu(gradX).Max(MathF.Abs):E3}, gradGates={HostReturner.ToCpu(gradGatesFull).Max(MathF.Abs):E3}");

                        }

                        // Промежуточное сохранение и телеметрия скорости (it/s и tokens/s)
                        if (globalStep % saveEverySteps == 0)
                        {
                            SafeTensorsSerializer.Save(currWeightsPath, allParams, saveAsFloat16: dataType==core.DataType.Float16);
                            SaveLog(logFile, globalStep, bestStep, bestLoss);

                            double elapsed = sw.Elapsed.TotalSeconds;
                            double itPerSec = stepsSinceLastLog / Math.Max(elapsed, 1e-6);
                            double tokPerSec = itPerSec * batchSize * maxLength;

                            Console.WriteLine(new string('-', 50));
                            Console.WriteLine($"Промежуточное сохранение на итерации {globalStep} | Loss: {scaledLossVal:F4} | {itPerSec:F2} it/s ({tokPerSec:F0} tok/s)");
                            Console.WriteLine(new string('-', 50));

                            sw.Restart();
                            stepsSinceLastLog = 0;
                        }
                        if (globalStep == 1)
                        {
                             // Console.ReadLine();
                        }
                    }
                }

                int processedSteps = Math.Max(1, batchCount - startBatchIdx);
                double averageLoss = totalLoss / processedSteps;
                Console.WriteLine($"--> Эпоха завершена! Средний Loss: {averageLoss:F4}");

                string finalWeightsPath = "linear_nas_llm_weights.safetensors";
                SafeTensorsSerializer.Save(finalWeightsPath, allParams, saveAsFloat16: dataType==core.DataType.Float16);
                Console.WriteLine($"--> Финальные веса сохранены в: {finalWeightsPath}");


                JITProgramCache.ClearCache();
            }
            finally
            {
                vk.DestroyInstance(instance, null);
            }
        }
        private static void SaveLog(string logFile, int currentIter, int bestIter, float bestLoss)
        {
            var payload = new TrainLogState
            {
                current_iteration = currentIter,
                best_iteration = bestIter,
                best_loss = bestLoss
            };
            string json = JsonSerializer.Serialize(payload, new JsonSerializerOptions { WriteIndented = true });
            File.WriteAllText(logFile, json, Encoding.UTF8);
        }
    }
}