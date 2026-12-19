using cstorchvk.compiler;
using cstorchvk.core;
using cstorchvk.examples;
using cstorchvk.gemma;
using cstorchvk.optim;
using Silk.NET.Vulkan;
using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using VulkanTest;

namespace cstorchvk
{
    class Program
    {
        static unsafe void GemmaTest()
        {
            Console.WriteLine("=== СКВОЗНОЙ ТЕСТ GEMMA LM: ОБУЧЕНИЕ -> SAFETENSORS -> KV-CACHE ГЕНЕРАЦИЯ ===");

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

                using var vDevice = new VirtualDevice(vk, devices, DataType.Float32);
                string kernelsDir = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "vulkan_kernels");
                var nn = new NnVkGlob(vDevice, kernelsDir);

                // 1. Конфигурация Gemma-2 Tiny
                var config = new GemmaConfig
                {
                    VocabSize = 64,
                    DModel = 64,
                    NumLayers = 2,
                    NumHeads = 4,
                    NumKvHeads = 4, // Поставьте 2 после добавления цикла GQA в flash_attention_bwd.comp
                    HeadDim = 16,
                    FfnHiddenDim = 128,
                    MaxSeqLen = 64,
                    RopeTheta = 10000.0f,
                    AttnLogitSoftCap = 50.0f,
                    FinalLogitSoftCap = 30.0f
                };

                // 2. Создаём обучаемую модель GemmaLM и оптимизатор AdamW
                using var trainModel = new GemmaLM(vDevice, nn, config, "gemma");
                var optimizer = new AdamW(vDevice, nn, trainModel.Parameters(), lr: 5e-3f, weightDecay: 0.01f);
                foreach(var tens in trainModel.Parameters())
                    if (tens.RequiresGrad == false)
                    {
                        Console.WriteLine($"тензор {tens.TensorID} имеет выключенный градиент!");
                        
                    }
                    else
                    {
tens.InitGradient();
                    }
                // Последовательность из 10 токенов: учим модель продолжать паттерн по префиксу
                int[] fullSequence = new int[] { 1, 4, 9, 16, 25, 36, 49, 60, 12, 63 };
                int[] inputX = fullSequence.Take(fullSequence.Length - 1).ToArray(); // [1, 4, 9, 16, 25, 36, 49, 60, 12]
                int[] targetY = fullSequence.Skip(1).ToArray();                        // [4, 9, 16, 25, 36, 49, 60, 12, 63]

                Console.WriteLine($"\nОбучающий вход X:  [{string.Join(", ", inputX)}]");
                Console.WriteLine($"Целевой выход Y:   [{string.Join(", ", targetY)}]\n");

                // 3. Цикл обучения (50 шагов)
                var sw = Stopwatch.StartNew();
                int epochs = 3;

                for (int step = 1; step <= epochs; step++)
                {
                    optimizer.ZeroGrad();

                    using var loss = trainModel.ForwardLoss(inputX, targetY, batch: 1, seqLen: inputX.Length);
                    float lossVal = HostReturner.ToCpu(loss).First();

                    AutoGrad.Backward(loss, nn);
                    if (false)
                    {
                        Console.WriteLine($"Grad FinalNorm.Gamma: {HostReturner.ToCpuGrad(trainModel.FinalNorm.Gamma).Max(MathF.Abs):E3}");
                        Console.WriteLine($"Grad Layer1 Wq:       {HostReturner.ToCpuGrad(trainModel.Layers.Last().Attention.Wq.Weight).Max(MathF.Abs):E3}");
                        Console.WriteLine($"Grad Layer0 Wq:       {HostReturner.ToCpuGrad(trainModel.Layers.First().Attention.Wq.Weight).Max(MathF.Abs):E3}");
                        Console.WriteLine($"Grad TokenEmbedding:  {HostReturner.ToCpuGrad(trainModel.TokenEmbedding.Weight).Max(MathF.Abs):E3}");
                    }

                    optimizer.Step();

                    if (step == 1 || step % 10 == 0 || step == epochs)
                    {
                        double itPerSec = step / sw.Elapsed.TotalSeconds;
                        Console.WriteLine($"Шаг {step,2}/{epochs} | Loss: {lossVal:F5} | Скорость: {itPerSec:F1} it/s");
                    }
                }

                // 4. Сохраняем веса обученной модели в файл .safetensors
                string checkpointPath = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "gemma_tiny_test.safetensors");
                trainModel.SaveWeights(checkpointPath, saveAsFloat16: false);
                long fileSizeKb = new FileInfo(checkpointPath).Length / 1024;
                Console.WriteLine($"\nВеса успешно сохранены в '{Path.GetFileName(checkpointPath)}' ({fileSizeKb} КБ).");

                // 5. Создаём НОВУЮ модель GemmaLM и загружаем в неё сохранённые веса
                using var inferenceModel = new GemmaLM(vDevice, nn, config, "gemma");
                inferenceModel.LoadWeights(checkpointPath, strict: true);
                Console.WriteLine("Веса загружены в новую модель inferenceModel (strict: true -> OK).");

                // 6. Проверяем авторегрессионную генерацию с KV-Cache!
                // Подаём только первые 3 токена [1, 4, 9] и просим догенерировать 6 следующих токенов (temperature = 0 -> жадный выбор)
                int[] prompt = new int[] { 1, 4, 9 };
                int tokensToGenerate = 6;

                var genSw = Stopwatch.StartNew();
                int[] generated = inferenceModel.Generate(
                    promptTokens: prompt,
                    maxNewTokens: tokensToGenerate,
                    temperature: 0.0f, // Детерминированный argmax
                    topK: 1);
                genSw.Stop();

                double tokPerSec = tokensToGenerate / genSw.Elapsed.TotalSeconds;

                Console.WriteLine("\n=== РЕЗУЛЬТАТ ГЕНЕРАЦИИ GEMMA С KV-CACHE ===");
                Console.WriteLine($"Промпт (3 токена):        [{string.Join(", ", prompt)}]");
                Console.WriteLine($"Эталон (9 токенов):       [{string.Join(", ", inputX)}]");
                Console.WriteLine($"Сгенерировано моделью:    [{string.Join(", ", generated)}]");
                Console.WriteLine($"Скорость генерации:       {tokPerSec:F1} токенов/сек");

                bool isExactMatch = generated.SequenceEqual(inputX);
                Console.WriteLine($"Полное совпадение:        {(isExactMatch ? "ДА (100% ТОЧНОСТЬ!)" : "ЧАСТИЧНОЕ (увеличьте число шагов обучения)")}");

                // Обязательно очищаем кэш ядер строго ДО выхода из using VirtualDevice!
                JITProgramCache.ClearCache();
            }
            finally
            {
                vk.DestroyInstance(instance, null);
            }
        }
        static unsafe void Main(string[] args)
        {
            //GemmaTest();
            //  Program2.Main2(args);
            //Program3.Run2();
            //Program3.Run();
            MonarchLinearTest.Run();
           // Program3.Run2();
            return;
            Console.WriteLine("=== ЗАПУСК ТЕСТОВОГО ПРОГОНА CSTORCHVK ===");

            using var vk = Vk.GetApi();

            // 1. Создаем Vulkan Instance (API Version 1.2)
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

            if (vk.CreateInstance(&createInfo, null, out var instance) != Result.Success)
                throw new Exception("Не удалось инициализировать Vulkan Instance.");

            try
            {
                // 2. Поиск всех поддерживаемых GPU
                var devices = VulkanDeviceDiscovery.GetSupportedDevices(vk, instance);
                Console.WriteLine($"Найдено поддерживаемых GPU: {devices.Count}");
                for (int i = 0; i < devices.Count; i++)
                {
                    Console.WriteLine($"  [{i}] {devices[i].Name} (Тип: {devices[i].DeviceType}, FP16: {devices[i].SupportsFloat16})");
                }

                if (devices.Count == 0)
                {
                    Console.WriteLine("Нет подходящих устройств с поддержкой Compute.");
                    return;
                }

                // 3. Создаем VirtualDevice из всех найденных карт (режим Float32)
                using var vDevice = new VirtualDevice(vk, devices, DataType.Float32);

                // Путь к папке с .spv файлами
                string kernelsDir = Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", "..", "..", "vulkan_klernels"));
                if (!Directory.Exists(kernelsDir))
                    kernelsDir = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "vulkan_klernels");

                var nn = new NnVkGlob(vDevice, kernelsDir);

                // 4. Подготовка тестовых данных: матрица [4 строки, 512 признаков]
                int rows = 4;
                int cols = 512;
                int totalElements = rows * cols;

                var rng = new Random(42);
                float[] hostX = new float[totalElements];
                float[] hostGamma = new float[cols];

                for (int i = 0; i < totalElements; i++) hostX[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
                for (int i = 0; i < cols; i++) hostGamma[i] = 1.0f;

                using var tensorX = new Tensor(hostX, new[] { rows, cols }, vDevice, "test_x");
                using var tensorGamma = new Tensor(hostGamma, new[] { cols }, vDevice, "test_gamma");

                // ------------------------------------------------------------
                // ТЕСТ 1: Slang GELU
                // ------------------------------------------------------------
                using var geluOut = nn.GELU(tensorX, "test_gelu");
                HostReturner.PrintTensor(geluOut, "GELU Output (Slang)");

                // ------------------------------------------------------------
                // ТЕСТ 2: Распределенный RMSNorm (GLSL + SharedHostBuffer)
                // ------------------------------------------------------------
                using var rmsOut = nn.RmsNorm(tensorX, tensorGamma, "test_rms", eps: 1e-6f);
                float[] gpuRms = HostReturner.ToCpu(rmsOut);
                float[] cpuRms = CpuRmsNormReference(hostX, hostGamma, rows, cols, 1e-6f);

                float maxRmsDiff = MaxAbsDiff(gpuRms, cpuRms);
                Console.WriteLine($"[RMSNorm] Макс. расхождение GPU vs CPU: {maxRmsDiff:E4} {(maxRmsDiff < 1e-5f ? "-> OK!" : "-> ОШИБКА!")}");

                // ------------------------------------------------------------
                // ТЕСТ 3: Распределенный Softmax (GLSL + SharedHostBuffer)
                // ------------------------------------------------------------
                using var softOut = nn.Softmax(tensorX, dim: -1, layerId: "test_softmax");
                float[] gpuSoft = HostReturner.ToCpu(softOut);
                float[] cpuSoft = CpuSoftmaxReference(hostX, rows, cols);

                float maxSoftDiff = MaxAbsDiff(gpuSoft, cpuSoft);
                Console.WriteLine($"[Softmax] Макс. расхождение GPU vs CPU: {maxSoftDiff:E4} {(maxSoftDiff < 1e-5f ? "-> OK!" : "-> ОШИБКА!")}");
                // В конце блока try в Main (до выхода из области видимости using var vDevice):
                JITProgramCache.ClearCache();

            }
            finally
            {
                JITProgramCache.ClearCache();
                vk.DestroyInstance(instance, null);
            }
        }

        // --- Эталонные CPU-функции для проверки точности ---
        static float[] CpuRmsNormReference(float[] x, float[] gamma, int rows, int cols, float eps)
        {
            float[] y = new float[x.Length];
            for (int r = 0; r < rows; r++)
            {
                double sumSq = 0;
                for (int c = 0; c < cols; c++)
                {
                    float v = x[r * cols + c];
                    sumSq += v * v;
                }
                float invRms = 1.0f / MathF.Sqrt((float)(sumSq / cols) + eps);
                for (int c = 0; c < cols; c++)
                {
                    y[r * cols + c] = x[r * cols + c] * invRms * gamma[c];
                }
            }
            return y;
        }

        static float[] CpuSoftmaxReference(float[] x, int rows, int cols)
        {
            float[] y = new float[x.Length];
            for (int r = 0; r < rows; r++)
            {
                float maxVal = float.NegativeInfinity;
                for (int c = 0; c < cols; c++) maxVal = MathF.Max(maxVal, x[r * cols + c]);

                double sumExp = 0;
                for (int c = 0; c < cols; c++)
                {
                    float e = MathF.Exp(x[r * cols + c] - maxVal);
                    y[r * cols + c] = e;
                    sumExp += e;
                }
                for (int c = 0; c < cols; c++) y[r * cols + c] /= (float)sumExp;
            }
            return y;
        }

        static float MaxAbsDiff(float[] a, float[] b)
        {
            float max = 0;
            for (int i = 0; i < a.Length; i++) max = MathF.Max(max, MathF.Abs(a[i] - b[i]));
            return max;
        }
    }
}
