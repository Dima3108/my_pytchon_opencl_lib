using cstorchvk.compiler;
using cstorchvk.core;
using cstorchvk.nn;
using Silk.NET.Vulkan;
using System;
using System.Collections.Generic;
using System.Text;

namespace VulkanTest
{
    public class Program2
    {
       public static unsafe void Main2(string[] args)
        {
            Console.WriteLine("=== СКВОЗНОЙ ТЕСТ ОБУЧЕНИЯ: Linear -> RMSNorm -> GELU -> Linear ===");

            using var vk = Vk.GetApi();
            var appInfo = new ApplicationInfo { SType = StructureType.ApplicationInfo, ApiVersion = Vk.Version12 };
            var createInfo = new InstanceCreateInfo { SType = StructureType.InstanceCreateInfo, PApplicationInfo = &appInfo };

            if (vk.CreateInstance(&createInfo, null, out var instance) != Result.Success)
                throw new Exception("Ошибка инициализации Vulkan Instance.");

            try
            {
                var devices = VulkanDeviceDiscovery.GetSupportedDevices(vk, instance);
                Console.WriteLine($"Активных GPU в VirtualDevice: {devices.Count}");

                using var vDevice = new VirtualDevice(vk, devices, DataType.Float32);

                string kernelsDir = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "vulkan_klernels");
                var nn = new NnVkGlob(vDevice, kernelsDir);

                // 1. Архитектура мини-сети: [Batch=2, SeqLen=8, In=64] -> Hidden=128 -> Out=32
                int batch = 2, seqLen = 8, inDim = 64, hiddenDim = 128, outDim = 32;

                using var fc1 = new Linear(vDevice, nn, inDim, hiddenDim, "fc1");
                using var fc2 = new Linear(vDevice, nn, hiddenDim, outDim, "fc2");

                // Обучаемый параметр gamma для RMSNorm
                float[] initGamma = new float[hiddenDim];
                Array.Fill(initGamma, 1.0f);
                using var rmsGamma = new Tensor(initGamma, new[] { hiddenDim }, vDevice, "rms1.gamma", requiresGrad: true);

                // Входные данные X и целевой тензор Target
                var rng = new Random(123);
                float[] hostX = new float[batch * seqLen * inDim];
                float[] hostTarget = new float[batch * seqLen * outDim];
                for (int i = 0; i < hostX.Length; i++) hostX[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
                for (int i = 0; i < hostTarget.Length; i++) hostTarget[i] = (float)(rng.NextDouble() * 0.5);

                using var x = new Tensor(hostX, new[] { batch, seqLen, inDim }, vDevice, "input_x", requiresGrad: true);
                using var target = new Tensor(hostTarget, new[] { batch, seqLen, outDim }, vDevice, "target_y", requiresGrad: false);

                // Локальная функция одного прохода Forward
                Tensor RunForwardPass(string stepTag)
                {
                    var h1 = fc1.Forward(x);
                    var h1Norm = nn.RmsNorm(h1, rmsGamma, $"{stepTag}_rms1");
                    var h1Act = nn.GELU(h1Norm, $"{stepTag}_gelu");
                    var logits = fc2.Forward(h1Act);
                    return nn.MseLoss(logits, target, $"{stepTag}_loss");
                }

                // 2. Прямой проход (Forward) и обратное распространение (Backward)
                using var loss = RunForwardPass("train_step0");
                float[] initialLoss = HostReturner.ToCpu(loss);
                Console.WriteLine($"Начальный Loss: {initialLoss[0]:F6}");

                AutoGrad.Backward(loss, nn);
                Console.WriteLine("AutoGrad.Backward успешно завершен!");

                // Проверяем, что градиенты дошли до самого первого слоя fc1.Weight и входного X
                float[] analyticalGradW1 = HostReturner.ToCpuGrad(fc1.Weight);
                float[] analyticalGradGamma = HostReturner.ToCpuGrad(rmsGamma);
                float[] analyticalGradX = HostReturner.ToCpuGrad(x);
                float[] analyticalGradLogits = HostReturner.ToCpuGrad(fc2.Weight);
                Console.WriteLine($"Норма градиента fc1.Weight.First(): {analyticalGradW1.First():E4}");
                Console.WriteLine($"Норма градиента rms1.Gamma.First(): {analyticalGradGamma.First():E4}");
                Console.WriteLine($"Норма градиента input_x.First():    {analyticalGradX.First():E4}");
                Console.WriteLine($"Норма градиента fc2.First():    {analyticalGradLogits.First():E4}");

                // 3. ЧИСЛЕННАЯ ПРОВЕРКА ГРАДИЕНТА (Gradient Check для элемента fc1.Weight[0])
                // 3. ЧИСЛЕННАЯ ПРОВЕРКА ГРАДИЕНТА (Gradient Check для нулевого элемента fc1.Weight)
                const float eps = 1e-3f;
                float[] weightsCopy = HostReturner.ToCpu(fc1.Weight);
                float origVal = weightsCopy[0];

                // L(w + eps)
                weightsCopy[0] = origVal + eps;
                HostSender.ToDevice(weightsCopy, fc1.Weight);
                using var lossPlus = RunForwardPass("grad_check_plus");
                float lPlus = HostReturner.ToCpu(lossPlus)[0];

                // L(w - eps)
                weightsCopy[0] = origVal - eps;
                HostSender.ToDevice(weightsCopy, fc1.Weight);
                using var lossMinus = RunForwardPass("grad_check_minus");
                float lMinus = HostReturner.ToCpu(lossMinus)[0];

                // Возвращаем исходный вес на место
                weightsCopy[0] = origVal;
                HostSender.ToDevice(weightsCopy, fc1.Weight);

                float numericalGrad = (lPlus - lMinus) / (2.0f * eps);
                float diff = MathF.Abs(analyticalGradW1[0] - numericalGrad);


                Console.WriteLine("\n--- ПРОВЕРКА ТОЧНОСТИ AUTOGRAD (GRADIENT CHECK) ---");
                Console.WriteLine($"Аналитический градиент (GPU Backward): {analyticalGradW1.First():F6}");
                Console.WriteLine($"Численный градиент (Finite Diff):    {numericalGrad:F6}");
                Console.WriteLine($"Абсолютная ошибка:                   {diff:E4} {(diff < 1e-3f ? "-> ТЕСТ ПРОЙДЕН!" : "-> РАСХОЖДЕНИЕ!")}");

                // Очищаем кэш ядер строго ДО уничтожения VirtualDevice!
                JITProgramCache.ClearCache();
            }
            finally
            {
                vk.DestroyInstance(instance, null);
            }
        }
    }
}
