using cstorchvk.compiler;
using cstorchvk.core;
using cstorchvk.io;
using cstorchvk.nn;
using cstorchvk.optim;
using Silk.NET.Vulkan;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Text;

namespace VulkanTest
{
    public class Program3
    {
        public static unsafe void Run()
        {
            Console.WriteLine("=== СКВОЗНОЙ ТЕСТ ОБУЧЕНИЯ RWKV-5 (EAGLE) НА VULKAN ===");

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

                // 1. Гиперпараметры мини-модели RWKV-5
                int batch = 1;
                int seqLen = 8;
                int vocabSize = 64;
                int dModel = 64;
                int numHeads = 4;      // headDim = 16 (до 64 для нашего ядра wkv5)
                int ffnHiddenDim = 128;

                // 2. Инициализируем слои модели
                using var embed = new Embedding(vDevice, nn, vocabSize, dModel, "rwkv_emb");
                using var rwkvBlock = new Rwkv5Block(vDevice, nn, dModel, numHeads, ffnHiddenDim, layerId: "rwkv_layer0");

                float[] finalGammaInit = new float[dModel];
                Array.Fill(finalGammaInit, 1.0f);
                using var finalNormGamma = new Tensor(finalGammaInit, new[] { dModel }, vDevice, "rwkv_final_norm.gamma", requiresGrad: true);

                using var lmHead = new Linear(vDevice, nn, dModel, vocabSize, "rwkv_lm_head");

                // 3. Собираем все обучаемые параметры и создаём оптимизатор AdamW
                var allParams = new List<Tensor> { embed.Weight, finalNormGamma, lmHead.Weight, lmHead.Bias };
                allParams.AddRange(rwkvBlock.Parameters());

                var optimizer = new AdamW(vDevice, nn, allParams, lr: 8e-3f, weightDecay: 0.01f);

                // 4. Подготавливаем входной массив X и желаемый отклик Y_1
                int[] X = new int[] { 2, 5, 12, 7, 33, 19, 41, 8 };
                int[] Y_1 = new int[] { 5, 12, 7, 33, 19, 41, 8, 63 };

                Console.WriteLine($"\nВходная последовательность X:   [{string.Join(", ", X)}]");
                Console.WriteLine($"Желаемый отклик Y_1 (Target):  [{string.Join(", ", Y_1)}]\n");

                var sw = Stopwatch.StartNew();

                // 5. Цикл обучения (40 шагов)
                int epochs = 40;
                for (int step = 1; step <= epochs; step++)
                {
                    optimizer.ZeroGrad();

                    // Forward pass (state = null, так как при обучении прогоняем всю последовательность целиком)
                    var h0 = embed.Forward(X, new[] { batch, seqLen });
                    var h1 = rwkvBlock.Forward(h0, state: null);
                    var hNorm = nn.RmsNorm(h1, finalNormGamma, "rwkv_final_rms");
                    var logits = lmHead.Forward(hNorm);

                    // Вычисляем CrossEntropyLoss
                    using var loss = nn.CrossEntropyLoss(logits, Y_1,layerId: "rwkv_ce_loss");
                    float lossVal = HostReturner.ToCpu(loss).First();

                    // Backward pass (включая рекуррентный откат матричного состояния WKV-5) и шаг AdamW
                    AutoGrad.Backward(loss, nn);
                    optimizer.Step();

                    if (step == 1 || step % 5 == 0 || step == epochs)
                    {
                        int[] currentY = PredictArgmaxTokens(logits, seqLen, vocabSize);
                        double itPerSec = step / sw.Elapsed.TotalSeconds;
                        Console.WriteLine($"Шаг {step,2}/{epochs} | Loss: {lossVal:F5} | {itPerSec:F1} it/s | Фактический Y: [{string.Join(", ", currentY)}]");
                    }
                }
                sw.Stop();

                // 6. Финальная проверка и сверка с пошаговым инференсом через Rwkv5LayerState (O(1) режим!)
                var evalH0 = embed.Forward(X, new[] { batch, seqLen });
                var evalH1 = rwkvBlock.Forward(evalH0, state: null);
                var evalNorm = nn.RmsNorm(evalH1, finalNormGamma, "rwkv_eval_rms");
                var evalLogits = lmHead.Forward(evalNorm);
                int[] Y = PredictArgmaxTokens(evalLogits, seqLen, vocabSize);

                int matches = 0;
                for (int i = 0; i < seqLen; i++)
                {
                    if (Y[i] == Y_1[i]) matches++;
                }

                Console.WriteLine("\n=== ИТОГ ПРОВЕРКИ RWKV-5 ===");
                Console.WriteLine($"Желаемый Y_1:    [{string.Join(", ", Y_1)}]");
                Console.WriteLine($"Фактический Y:   [{string.Join(", ", Y)}]");
                Console.WriteLine($"Точность (Acc):  {matches}/{seqLen} ({(matches * 100.0 / seqLen):F1}%)");
                Console.WriteLine($"средняя скорость в итерациях:{(double)epochs/sw.Elapsed.TotalSeconds} it/s");
                // Обязательно очищаем кэш ядер строго ДО выхода из using VirtualDevice!
                JITProgramCache.ClearCache();
            }
            finally
            {
                vk.DestroyInstance(instance, null);
            }
        }

        public static unsafe void Run2()
        {
            Console.WriteLine("=== ТЕСТ ОБУЧЕНИЯ TRANSFORMER LM НА VULKAN ===");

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

                // 1. Гиперпараметры мини-трансформера
                int batch = 1;
                int seqLen = 8;
                int vocabSize = 64;
                int dModel = 64;
                int numHeads = 4;      // headDim = 16 (кратно 16 для FlashAttention)
                int ffnHiddenDim = 128;

                // 2. Инициализируем слои модели
                using var embed = new Embedding(vDevice, nn, vocabSize, dModel, "tok_emb");
                using var block1 = new TransformerBlock(vDevice, nn, dModel, numHeads, ffnHiddenDim, isCausal: true, layerId: "layer0");

                float[] finalGammaInit = new float[dModel];
                Array.Fill(finalGammaInit, 1.0f);
                using var finalNormGamma = new Tensor(finalGammaInit, new[] { dModel }, vDevice, "final_norm.gamma", requiresGrad: true);

                using var lmHead = new Linear(vDevice, nn, dModel, vocabSize, "lm_head");

                // 3. Собираем все обучаемые параметры и создаём оптимизатор AdamW
                var allParams = new List<Tensor> { embed.Weight, finalNormGamma, lmHead.Weight, lmHead.Bias };
                allParams.AddRange(block1.Parameters());

                var optimizer = new AdamW(vDevice, nn, allParams, lr: 5e-3f, weightDecay: 0.01f);

                // 4. Подготавливаем входной массив токенов X и желаемый отклик Y_1
                // Например, задача сдвига/повторения паттерна токенов
                int[] X = new int[] { 2, 5, 12, 7, 33, 19, 41, 8 };
                int[] Y_1 = new int[] { 5, 12, 7, 33, 19, 41, 8, 63 };

                Console.WriteLine($"\nВходная последовательность X:   [{string.Join(", ", X)}]");
                Console.WriteLine($"Желаемый отклик Y_1 (Target):  [{string.Join(", ", Y_1)}]\n");

                // 5. Цикл обучения (40 шагов)
                int epochs = 80;
                var timer = Stopwatch.StartNew();
                for (int step = 1; step <= epochs; step++)
                {
                    optimizer.ZeroGrad();

                    // Forward pass
                    var h0 = embed.Forward(X, new[] { batch, seqLen });
                    //Console.WriteLine($"h0 max abs: {HostReturner.ToCpu(h0).Max(MathF.Abs)}");

                    var h1 = block1.Forward(h0, posOffset: 0);
                   // Console.WriteLine($"h1 max abs: {HostReturner.ToCpu(h1).Max(MathF.Abs)}");

                    var hNorm = nn.RmsNorm(h1, finalNormGamma, "final_rms");
                   // Console.WriteLine($"hNorm max abs: {HostReturner.ToCpu(hNorm).Max(MathF.Abs)}");

                    var logits = lmHead.Forward(hNorm);
                    //Console.WriteLine($"logits max abs: {HostReturner.ToCpu(logits).Max(MathF.Abs)}");


                    // Вычисляем CrossEntropyLoss
                    using var loss = nn.CrossEntropyLoss(logits, Y_1,layerId: "ce_loss");
                    float lossVal = HostReturner.ToCpu(loss).First();

                    // Backward pass и обновление весов
                    AutoGrad.Backward(loss, nn);
                    optimizer.Step();

                    if (step == 1 || step % 5 == 0 || step == epochs)
                    {
                        int[] currentY = PredictArgmaxTokens(logits, seqLen, vocabSize);
                        Console.WriteLine($"Шаг {step,2}/{epochs} | Loss: {lossVal:F5} | Фактический Y: [{string.Join(", ", currentY)}]");
                    }
                }
                timer.Stop();
                double time_ = (double)epochs / timer.Elapsed.TotalSeconds;
                Console.WriteLine($"среднея скорость:{time_} it/s");
                // 6. Финальная проверка совпадения Y и Y_1
                var finalH0 = embed.Forward(X, new[] { batch, seqLen });
                var finalH1 = block1.Forward(finalH0, posOffset: 0);
                var finalNorm = nn.RmsNorm(finalH1, finalNormGamma, "eval_rms");
                var finalLogits = lmHead.Forward(finalNorm);
                int[] Y = PredictArgmaxTokens(finalLogits, seqLen, vocabSize);

                int matches = 0;
                for (int i = 0; i < seqLen; i++)
                {
                    if (Y[i] == Y_1[i]) matches++;
                }

                Console.WriteLine("\n=== ИТОГ ПРОВЕРКИ ===");
                Console.WriteLine($"Желаемый Y_1:    [{string.Join(", ", Y_1)}]");
                Console.WriteLine($"Фактический Y:   [{string.Join(", ", Y)}]");
                Console.WriteLine($"Точность (Acc):  {matches}/{seqLen} ({(matches * 100.0 / seqLen):F1}%)");
                // Сохраняем все параметры в FP32 (или передайте saveAsFloat16: true для сжатия файла в 2 раза)
                SafeTensorsSerializer.Save("my_transformer.safetensors", allParams, saveAsFloat16: false);

                // Обязательно очищаем кэш ядер до выхода из using VirtualDevice!
                JITProgramCache.ClearCache();
            }
            finally
            {
                vk.DestroyInstance(instance, null);
            }
        }

        /// <summary>
        /// Скачивает логиты [1, SeqLen, VocabSize] с GPU и находит индекс максимального значения (argmax) для каждого токена.
        /// </summary>
        private static int[] PredictArgmaxTokens(Tensor logits, int seqLen, int vocabSize)
        {
            float[] hostLogits = HostReturner.ToCpu(logits);
            int[] predicted = new int[seqLen];

            //for (int s = 0; s < seqLen; s++)
            Parallel.For(0, seqLen, s =>
            {
                int rowOffset = s * vocabSize;
                float maxVal = float.NegativeInfinity;
                int bestId = 0;

                for (int v = 0; v < vocabSize; v++)
                {
                    float val = hostLogits[rowOffset + v];
                    if (val > maxVal)
                    {
                        maxVal = val;
                        bestId = v;
                    }
                }
                predicted[s] = bestId;
            });

            return predicted;
        }
    }
}


namespace cstorchvk.examples
{
    public static unsafe class MonarchLinearTest
    {
        public static void Run()
        {
            Console.WriteLine("=== Тест обучаемости универсального прямоугольного MonarchLinear (FP16) ===");

            using var vk = Vk.GetApi();
            var appInfo = new ApplicationInfo { SType = StructureType.ApplicationInfo, ApiVersion = Vk.Version12 };
            var createInfo = new InstanceCreateInfo { SType = StructureType.InstanceCreateInfo, PApplicationInfo = &appInfo };
            if (vk.CreateInstance(&createInfo, null, out var instance) != Result.Success)
                throw new Exception("Ошибка Vulkan Instance.");

            try
            {
                var devices = VulkanDeviceDiscovery.GetSupportedDevices(vk, instance);
                using var vDevice = new VirtualDevice(vk, devices, DataType.Float32);
                string kernelsDir = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "vulkan_kernels");
                var nn = new NnVkGlob(vDevice, kernelsDir);

                int batch = 4;
                int seqLen = 16;
                int inFeatures = 300;   // 15 x 20
                int outFeatures = 120;  // 10 x 12

                using var layer = new MonarchLinear(vDevice, nn, inFeatures, outFeatures, hasBias: true, layerId: "test_monarch");
                Console.WriteLine($"Разложение: {inFeatures} ({layer.Bin}x{layer.Nin}) -> {outFeatures} ({layer.Bout}x{layer.Nout}) | " +
                                  $"Параметров: {layer.Parameters().Sum(p => p.Size)} (вместо {inFeatures * outFeatures + outFeatures})");

                // Генерируем фиксированный вход X и целевой выход Y_target
                var rng = new Random(42);
                float[] hostX = Enumerable.Range(0, batch * seqLen * inFeatures)
                    .Select(_ => (float)(rng.NextDouble() * 2.0 - 1.0))
                    .ToArray();

                // Целевой сигнал: простая нелинейная комбинация входа
                float[] hostTarget = new float[batch * seqLen * outFeatures];
                for (int t = 0; t < batch * seqLen; t++)
                {
                    for (int o = 0; o < outFeatures; o++)
                    {
                        hostTarget[t * outFeatures + o] =
                            0.5f * hostX[t * inFeatures + (o % inFeatures)] -
                            0.3f * hostX[t * inFeatures + ((o * 3 + 7) % inFeatures)] + 0.25f;
                    }
                }

                var x = new Tensor(hostX, new[] { batch, seqLen, inFeatures }, vDevice, "test_x", requiresGrad: true);
                var yTarget = new Tensor(hostTarget, new[] { batch, seqLen, outFeatures }, vDevice, "test_target", requiresGrad: false);

                var optimizer = new AdamW(vDevice, nn, layer.Parameters(), lr: 5e-3f, weightDecay: 0.01f, eps: 1e-4f);

                for (int step = 1; step <= 150; step++)
                {
                    optimizer.ZeroGrad();
                    x.Grad = null;

                    var yPred = layer.Forward(x);

                    // Считаем MSE Loss = mean((yPred - yTarget)^2)
                    /*var diff = nn.Sub(yPred, yTarget, $"diff_{step}");
                    var sq = nn.Mul(diff, diff, $"sq_{step}");
                    var loss = nn.Mean(sq, $"loss_{step}");*/
                     var loss = nn.MseLoss(yPred, yTarget);
                   // var loss = nn.CrossEntropyLoss(yPred, hostTarget);
                    float lossVal = HostReturner.ToCpu(loss).First();
                    AutoGrad.Backward(loss, nn);

                    if (step%50==0)
                    {
                        float gWR = HostReturner.ToCpu(layer.WeightR.Grad!).Max(MathF.Abs);
                        float gWL = HostReturner.ToCpu(layer.WeightL.Grad!).Max(MathF.Abs);
                        float gB = HostReturner.ToCpu(layer.Bias!.Grad!).Max(MathF.Abs);
                        float gX = HostReturner.ToCpu(x.Grad!).Max(MathF.Abs);
                        Console.WriteLine($"[Градиенты Шаг {step}] max|dWR|={gWR:E3}, max|dWL|={gWL:E3}, max|dBias|={gB:E3}, max|dX|={gX:E3}");
                    }

                    optimizer.Step();

                    if (step == 1 || step % 30 == 0)
                        Console.WriteLine($"Шаг {step,3}/150 | MSE Loss: {lossVal:F6}");
                }

                Console.WriteLine("=== Тест MonarchLinear завершён! ===");
            }
            finally
            {
                vk.DestroyInstance(instance, null);
            }
        }
    }
}
