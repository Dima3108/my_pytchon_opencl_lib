using cstorchvk.compiler;
using cstorchvk.core;
using cstorchvk.io;
using cstorchvk.nn;
using Silk.NET.Vulkan;
using System;
using System.Collections.Generic;
using System.ComponentModel.DataAnnotations;
using System.IO;
using System.Linq;

namespace cstorchvk.examples
{
    public class Program
    {
        static void Main(string[] args) => LinearLLMValidator.RunValidation();
    }
    public static unsafe class LinearLLMValidator
    {
        public static void RunValidation()
        {
            // 1. Конфигурация тестирования
            string weightsPath = @"C:\Users\Дмитрий\github_repo\my_pytchon_opencl_lib\csharp\cstorchcl\TrainLinearLM\bin\Debug\net10.0\bestnaweight.safetensors";
            string configPath = @"C:\LLModels\MyModel\tokenizer_config.json";
            int maxNewTokens = 50;
            float temperature = 0.1f;
            int topK = 40;
            float topP = 0.90f;
            double naAlpha = 1.2;
            double naK = 10.0; // T = topK * naK (или vocabSize * naK, как в вашем эталоне)

            string[] testPrompts = new[]
            {
                "У лукоморья дуб зеленый;",
                "public static void Main(string[] args) {",
                "[instruction_begin]\n[agent_role]='Ассистент'\n[agent_command]=",
                "The cat is sitting in the",
                "(2.3 -11)/(3.14*",
                "Согласно рейтингу, Вена признана",
                "2+3 =",
                "расскажи о выдрах",
                "function GetAnimal(f) {\n if(f<2.5){/*здесь создай класс кота с именем 'tom'*/ }\nelse{ /*а здесь создай класс мышонок с именем 'gerry'*/ }\n}\n",
                "сложи числа 56 и 7"
            };

            if (!File.Exists(configPath))
            {
                Console.WriteLine($"--> [ОШИБКА] Конфигурация токенизатора {configPath} не найдена!");
                return;
            }

            if (!File.Exists(weightsPath))
            {
                Console.WriteLine($"--> [ФОКУС] Файл {weightsPath} еще не создан. Ожидайте новых рекордов...");
                return;
            }

            var tokenizer = new CustomBPETokenizer();
            tokenizer.LoadFromJson(configPath);
            int padId = tokenizer.SpecialTokens.GetValueOrDefault("[PAD]", 0);
            int eosId = tokenizer.SpecialTokens.GetValueOrDefault("[EOS]", 3);

            // Инициализация Vulkan
            using var vk = Vk.GetApi();
            var appInfo = new ApplicationInfo { SType = StructureType.ApplicationInfo, ApiVersion = Vk.Version12 };
            var createInfo = new InstanceCreateInfo { SType = StructureType.InstanceCreateInfo, PApplicationInfo = &appInfo };

            if (vk.CreateInstance(&createInfo, null, out var instance) != Result.Success)
                throw new Exception("Ошибка инициализации Vulkan Instance.");

            try
            {
                var devices = VulkanDeviceDiscovery.GetSupportedDevices(vk, instance);
                using var vDevice = new VirtualDevice(vk, devices,cstorchvk.core. DataType.Float16);
                string kernelsDir = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "vulkan_kernels");
                var nn = new NnVkGlob(vDevice, kernelsDir);

                int rawVocabSize = Math.Max(tokenizer.InverseVocab.Count, tokenizer.VocabSize) + 256;
                int vocabSize = ((rawVocabSize + vDevice.DeviceCount - 1) / vDevice.DeviceCount) * vDevice.DeviceCount;

                // Создаём модель в режиме Eval() (отключает Dropout)
                using var model = new LinearLanguageModel(
                    vDevice, nn, vocabSize, dModel: 300, dState: 50, numLayers: 12, dropout: 0.0f);

                SafeTensorsSerializer.Load(weightsPath, model.Parameters());
                model.Eval();

                Console.WriteLine("\n" + new string('=', 80));
                Console.WriteLine($"--> ЗАПУСК АНАЛИТИЧЕСКОГО ТЕСТИРОВАНИЯ ЧЕКПОИНТА: {weightsPath}");
                Console.WriteLine(new string('=', 80));

                var rng = new Random(42);
                var punctSkipSet = new HashSet<string> { " ", "\n", "", ".", "," };

                for (int i = 0; i < testPrompts.Length; i++)
                {
                    string prompt = testPrompts[i];
                    Console.WriteLine($"\n[ТЕСТ №{i + 1}] Ввод пользователя: \"{prompt.Replace("\n", " ")}\"");
                    Console.WriteLine(new string('-', 50));
                    Console.WriteLine("Процесс генерации и уверенность сети:");

                    // 1. Кодируем промпт без спецтокенов и чистим от PAD
                    int[] currentIds = tokenizer.EncodeNoPacket(prompt)
                        .Where(id => id != padId)
                        .ToArray();

                    if (currentIds.Length == 0)
                        currentIds = new[] { tokenizer.SpecialTokens.GetValueOrDefault("[BOS]", 2) };

                    var historyIds = new List<int>(currentIds);
                    var generatedTokens = new List<int>();
                    var confidences = new List<double>();

                    // Сбрасываем состояние скрытой памяти перед каждым промптом
                    VirtualBuffer?[]? testHiddenStates = null;
                    // Точный аналог Python-эталона: прогоняем contextWindow (до 50 последних токенов)
                    int windowSize = Math.Min(historyIds.Count, maxNewTokens);
                    int[] contextWindow = historyIds.Skip(historyIds.Count - windowSize).ToArray();
                    // --- ФАЗА 1: PREFILL (прогоняем весь промпт за 1 вызов для прогрева hiddenStates) ---
                    var prefillLogits = model.Forward(
    contextWindow,
    new[] { 1, contextWindow.Length },
    ref testHiddenStates);
                    float[] lastTokenLogits = ExtractLastTokenLogits(prefillLogits, contextWindow.Length, vocabSize);

                    // --- ФАЗА 2: ПОШАГОВАЯ АВТОРЕГРЕССИЯ ---
                    for (int stepIdx = 0; stepIdx < maxNewTokens; stepIdx++)
                    {
                        // 1. Температура
                        double[] scaledLogits = new double[vocabSize];
                        for (int v = 0; v < vocabSize; v++)
                            scaledLogits[v] = lastTokenLogits[v] / temperature;

                        // 2. Мягкий штраф за повторения (Repetition Penalty = 1.3)
                        if (generatedTokens.Count > 0)
                        {
                            const double repPenalty = 1.3;
                            foreach (int prevTok in generatedTokens.Distinct())
                            {
                                string tokStr = tokenizer.Decode(new[] { prevTok }).Trim();
                                if (punctSkipSet.Contains(tokStr)) continue;

                                if (scaledLogits[prevTok] > 0) scaledLogits[prevTok] /= repPenalty;
                                else scaledLogits[prevTok] *= repPenalty;
                            }

                            // Усиленный штраф за точный повтор предыдущего токена (Last Token Penalty = 3.0)
                            int lastTok = generatedTokens[^1];
                            const double lastPenalty = 3.0;
                            if (scaledLogits[lastTok] > 0) scaledLogits[lastTok] /= lastPenalty;
                            else scaledLogits[lastTok] *= lastPenalty;
                        }

                        // 3. Блокируем досрочный [EOS] на первых 25 шагах
                        if (stepIdx < 25 && eosId < vocabSize)
                            scaledLogits[eosId] = double.NegativeInfinity;

                        // 4. Оставляем только TOP-K (40) лучших кандидатов
                        var topKCandidates = scaledLogits
                            .Select((val, idx) => (Val: val, Idx: idx))
                            .OrderByDescending(x => x.Val)
                            .Take(topK)
                            .ToArray();

                        double[] topKLogits = topKCandidates.Select(x => x.Val).ToArray();
                        int[] topKIndices = topKCandidates.Select(x => x.Idx).ToArray();

                        // 5. Считаем вероятности вашим NASoftmax только для TOP-K кандидатов
                        double[] topKProbs = NonlinearAmplifierForward(topKLogits, alpha: naAlpha, T: topK * naK);

                        // 6. Применяем Top-P (Nucleus Sampling = 0.90) внутри TOP-K
                        double cumProb = 0.0;
                        double normSum = 0.0;
                        for (int k = 0; k < topKProbs.Length; k++)
                        {
                            // Всегда оставляем хотя бы 1-й самый вероятный токен (аналог sorted_indices_to_remove[0] = 0)
                            if (k > 0 && cumProb > topP)
                            {
                                topKProbs[k] = 0.0;
                            }
                            else
                            {
                                cumProb += topKProbs[k];
                                normSum += topKProbs[k];
                            }
                        }
                        for (int k = 0; k < topKProbs.Length; k++)
                            topKProbs[k] /= normSum;

                        // 7. Сэмплируем индекс из распределения (аналог torch.multinomial)
                        int sampledRelIdx = SampleMultinomial(topKProbs, rng);
                        int nextTokenId = topKIndices[sampledRelIdx];
                        double tokenConfidence = topKProbs[sampledRelIdx] * 100.0;

                        string singleTokenStr = tokenizer.Decode(new[] { nextTokenId });
                        string cleanTokenPrint = singleTokenStr.Replace("\n", "\\n");
                        Console.WriteLine($"  └── Токен: '{cleanTokenPrint}' | Уверенность: {tokenConfidence:F2}%");

                        historyIds.Add(nextTokenId);
                        generatedTokens.Add(nextTokenId);
                        confidences.Add(tokenConfidence);

                        if (nextTokenId == eosId)
                        {
                            Console.WriteLine("  [INFO] Модель сгенерировала токен [EOS]. Остановка.");
                            break;
                        }

                        // 8. Подаём новый сгенерированный токен на следующий шаг (с сохранением testHiddenStates)
                       // Используйте код с осторожностью.
var stepLogits = model.Forward(
new[] { nextTokenId },
new[] { 1, 1 },
ref testHiddenStates);
                        lastTokenLogits = ExtractLastTokenLogits(stepLogits, 1, vocabSize);
                    }
                    string finalGeneration = tokenizer.Decode(generatedTokens);
                    double avgConf = confidences.Count > 0 ? confidences.Average() : 0.0;
                    Console.WriteLine(new string('-', 50));
                    Console.WriteLine($"Итоговое ПРОДОЛЖЕНИЕ текста:\n>>> {finalGeneration}");
                    Console.WriteLine($"Средняя уверенность сети в этом треке: {avgConf:F2}%");
                    Console.WriteLine(new string('-', 50));
                }
                Console.WriteLine("\n--> Аналитическая валидация завершена!");
                JITProgramCache.ClearCache();
                Console.ReadLine();
            }
            finally
            {
                vk.DestroyInstance(instance, null);
            }
        }
        /// 
        /// Извлекает срез логитов последнего токена [vocabSize] из тензора [1, seqLen, vocabSize].
        /// 
        private static float[] ExtractLastTokenLogits(Tensor logits, int seqLen, int vocabSize)
        {
            float[] all = HostReturner.ToCpu(logits);
            float[] last = new float[vocabSize];
            int offset = (seqLen - 1) * vocabSize;
            Array.Copy(all, offset, last, 0, vocabSize);
            return last;
        }
        /// 
        /// Ваш прототип NASoftmax (стабилизированный двухступенчатый нелинейный усилитель).
        /// 
        private static double[] NonlinearAmplifierForward(double[] array, double alpha = 1.2, double T = 400.0)
        {
            int n = array.Length;
            double maxInput = array.Max();
            double[] u = new double[n];
            double sumU = 0.0;
            for (int j = 0; j < n; j++)
            {
                double w = alpha - Math.Pow(alpha, array[j] - maxInput);
                u[j] = 1.0 / (1.0 + w);
                sumU += u[j];
            }
            double[] v = new double[n];
            double maxV = (1.0 / alpha) / sumU;
            for (int j = 0; j < n; j++)
                v[j] = u[j] / sumU;
            double[] z = new double[n];
            double sumZ = 0.0;
            for (int j = 0; j < n; j++)
            {
                double stabilizedArg = (v[j] - maxV) * T;
                z[j] = Math.Exp(stabilizedArg) * (1.0 - v[j]);
                sumZ += z[j];
            }
            double[] result = new double[n];
            for (int i = 0; i < n; i++)
                result[i] = z[i] / sumZ;
            return result;
        }
        private static int SampleMultinomial(double[] probs, Random rng)
        {
            double r = rng.NextDouble();
            double cdf = 0.0;
            for (int i = 0; i < probs.Length; i++)
            {
                cdf += probs[i];
                if (r <= cdf) return i;
            }
            return probs.Length - 1;
        }
    }
}