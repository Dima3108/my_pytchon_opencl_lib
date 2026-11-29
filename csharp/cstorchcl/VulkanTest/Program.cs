using System;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using Silk.NET.Vulkan;
using cstorchvk.core;
using cstorchvk.compiler;
using VulkanTest;

namespace cstorchvk
{
    class Program
    {
        static unsafe void Main(string[] args)
        {
            Program2.Main2(args);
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
