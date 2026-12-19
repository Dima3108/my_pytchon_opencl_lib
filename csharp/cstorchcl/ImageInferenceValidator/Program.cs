using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Silk.NET.Vulkan;
using cstorchvk.compiler;
using cstorchvk.core;
using cstorchvk.io;
using cstorchvk.nn;
using cstorchvulkan.nn;
using MultimodalTrainer;

namespace TrainImageToText
{
    public class Program
    {
        static void Main(string[] args)
        {
            MultimodalInferenceValidator.Run();
            Console.ReadKey();
            return;
            string weigthPath = @"C:\Users\Дмитрий\github_repo\my_pytchon_opencl_lib\csharp\cstorchcl\TrainImageToText\bin\Debug\net10.0\m_vlm_flickr30k.safetensors";
            string tokenizerPath = @"C:\Users\Дмитрий\github_repo\my_pytchon_opencl_lib\csharp\cstorchcl\TrainImageToText\bin\Debug\net10.0\flickr30k_bpe.json";
            ImageInferenceValidator.RunFromFileList(weightsPath:weigthPath,tokenizerPath:tokenizerPath);
        }
    }
    public static unsafe class ImageInferenceValidator
    {
        public static void RunFromFileList(
            string imagesListPath = "images.txt",
            string weightsPath = "vlm_flickr8k.safetensors",
            string tokenizerPath = "flickr8k_bpe.json")
        {
            if (!File.Exists(imagesListPath))
            {
                // Создаём шаблон images.txt, если файла ещё нет
                File.WriteAllLines(imagesListPath, new[]
                {
                    "# Укажите пути к тестовым изображениям (по одному на строку):",
                    @"C:\LLModels\ImageToTextDatasets\test_dog.jpg",
                    @"C:\LLModels\ImageToTextDatasets\test_table.png"
                });
                Console.WriteLine($"Создан шаблон {imagesListPath}. Добавьте в него пути к картинкам и перезапустите.");
                return;
            }

            var imagePaths = File.ReadAllLines(imagesListPath)
                .Select(l => l.Trim().Trim('"'))
                .Where(l => !string.IsNullOrWhiteSpace(l) && !l.StartsWith("#"))
                .ToArray();

            if (imagePaths.Length == 0)
            {
                Console.WriteLine($"Файл {imagesListPath} пуст.");
                return;
            }

            if (!File.Exists(tokenizerPath) || !File.Exists(weightsPath))
            {
                Console.WriteLine($"Не найдены файлы модели ({weightsPath}) или токенизатора ({tokenizerPath}).");
                return;
            }

            // 1. Загружаем токенизатор
            var tokenizer = new CustomBPETokenizer();
            tokenizer.LoadFromJson(tokenizerPath);

            int padId = tokenizer.SpecialTokens.GetValueOrDefault("[PAD]", 0);
            int unkId = tokenizer.SpecialTokens.GetValueOrDefault("[UNK]", 1);
            int bosId = tokenizer.SpecialTokens.GetValueOrDefault("[BOS]", 2);
            int eosId = tokenizer.SpecialTokens.GetValueOrDefault("[EOS]", 3);

            // 2. Инициализируем Vulkan (FP16)
            using var vk = Vk.GetApi();
            var appInfo = new ApplicationInfo { SType = StructureType.ApplicationInfo, ApiVersion = Vk.Version12 };
            var createInfo = new InstanceCreateInfo { SType = StructureType.InstanceCreateInfo, PApplicationInfo = &appInfo };
            if (vk.CreateInstance(&createInfo, null, out var instance) != Result.Success)
                throw new Exception("Ошибка инициализации Vulkan Instance.");

            try
            {
                var devices = VulkanDeviceDiscovery.GetSupportedDevices(vk, instance);
                using var vDevice = new VirtualDevice(vk, devices, DataType.Float16);
                string kernelsDir = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "vulkan_kernels");
                var nn = new NnVkGlob(vDevice, kernelsDir);

                int rawVocabSize = Math.Max(tokenizer.InverseVocab.Count, tokenizer.VocabSize) + 256;
                int vocabSize = ((rawVocabSize + vDevice.DeviceCount - 1) / vDevice.DeviceCount) * vDevice.DeviceCount;

                // 3. Создаём и загружаем ImageReadLanguageModel (архитектура 1-в-1 как при обучении)
                using var model = new MonarchImageReadLanguageModel(
                    vDevice,
                    nn,
                    vocabSize: vocabSize,
  dVision: 256,
                    visionHeads: 4,
                    numVisionLayers: 3,
                    dModel: 192,
                    numQHeads: 6,
                    numKvHeads: 2,
                    numDecoderLayers: 3,
                    dropout: 0.0f);

                SafeTensorsSerializer.Load(weightsPath, model.Parameters());
                model.Eval();

                int[] promptIds = new[] { bosId }.Concat(tokenizer.EncodeNoPacket("Describe the image: ")).ToArray();

                // Параметры сэмплинга
                int maxNewTokens = 55;
                float temperature = 0.5f;
                int topK = 20;
                float topP = 0.90f;
                var rng = new Random(42);
                var punctSkip = new HashSet<string> {   };

                Console.WriteLine("\n" + new string('=', 80));
                Console.WriteLine($"--> ИНФЕРЕНС ImageReadLanguageModel ({weightsPath}) по списку {imagesListPath}");
                Console.WriteLine(new string('=', 80));

                for (int idx = 0; idx < imagePaths.Length; idx++)
                {
                    string imgPath = imagePaths[idx];
                    Console.WriteLine($"\n[КАРТИНКА №{idx + 1}] Файл: {imgPath}");

                    if (!File.Exists(imgPath))
                    {
                        Console.WriteLine("  [ОШИБКА] Файл не найден, пропускаем.");
                        continue;
                    }

                    Console.WriteLine(new string('-', 50));
                    Console.WriteLine("Процесс генерации описания:");

                    // Нарезаем картинку на патчи 224x224
                    float[] patches = ImagePatchExtractor.ExtractPatchesFromFile(imgPath, imageSize: 224, patchSize: 16);

                    var currentTextIds = new List<int>(promptIds);
                    var generatedTokens = new List<int>();
                    var confidences = new List<double>();

                    for (int step = 0; step < maxNewTokens; step++)
                    {
                        var logits = model.Forward(patches, currentTextIds.ToArray(),1, currentTextIds.Count);
                        float[] allLogits = HostReturner.ToCpu(logits);
                        int totalLen = logits.Shape[1];
                        int lastOffset = (totalLen - 1) * vocabSize;

                        // 1. Масштабируем логиты температурой
                        int realVocabLimit = Math.Min(vocabSize, tokenizer.IdToBytes.Count);
                        double[] scaledLogits = new double[realVocabLimit];
                        for (int v = 0; v < realVocabLimit; v++)
                            scaledLogits[v] = allLogits[lastOffset + v] / temperature;


                        // 2. Блокируем служебные токены ([PAD], [UNK], и [EOS] на первых 6 словах)
                        scaledLogits[padId] = double.NegativeInfinity;
                        scaledLogits[unkId] = double.NegativeInfinity;
                        if (step < 6 && eosId < vocabSize)
                            scaledLogits[eosId] = double.NegativeInfinity;
                       
                        // 3. Штраф за повторения (Repetition Penalty)
                        if (generatedTokens.Count > 0)
                        {
                            foreach (int prevTok in generatedTokens.Distinct())
                            {
                                string s = tokenizer.Decode(new[] { prevTok }).Trim();
                                if (punctSkip.Contains(s)) continue;

                                if (scaledLogits[prevTok] > 0) scaledLogits[prevTok] /= 1.3;
                                else scaledLogits[prevTok] *= 1.3;
                            }
 if (generatedTokens.Count > 0 && generatedTokens[^1] == 39) scaledLogits[39] = double.NegativeInfinity;
                            int lastTok = generatedTokens[^1];
                            if (scaledLogits[lastTok] > 0) scaledLogits[lastTok] /= 2.5;
                            else scaledLogits[lastTok] *= 2.5;
                        }

                        // 4. Top-K (20) + NASoftmax + Top-P (0.90)
                        var topKCandidates = scaledLogits
                            .Select((val, i) => (Val: val, Idx: i))
                            .OrderByDescending(x => x.Val)
                            .Take(topK)
                            .ToArray();

                        double[] topKProbs = NonlinearAmplifierForward(
                            topKCandidates.Select(x => x.Val).ToArray(),
                            alpha: 1.2,
                            T: topK * 10.0);

                        double cumProb = 0.0, normSum = 0.0;
                        for (int k = 0; k < topKProbs.Length; k++)
                        {
                            if (k > 0 && cumProb > topP) topKProbs[k] = 0.0;
                            else { cumProb += topKProbs[k]; normSum += topKProbs[k]; }
                        }
                        for (int k = 0; k < topKProbs.Length; k++) topKProbs[k] /= normSum;

                        int sampledRel = SampleMultinomial(topKProbs, rng);
                        int nextTokenId = topKCandidates[sampledRel].Idx;
                        double conf = topKProbs[sampledRel] * 100.0;

                        if (nextTokenId == eosId)
                        {
                            Console.WriteLine("  [INFO] Сгенерирован [EOS].");
                            break;
                        }

                        string tokStr = tokenizer.Decode(new[] { nextTokenId }).Replace("\n", "\\n");
                        Console.WriteLine($"  └── Токен: '{tokStr}' ,ID={nextTokenId}| Уверенность: {conf:F2}%");

                        generatedTokens.Add(nextTokenId);
                        currentTextIds.Add(nextTokenId);
                        confidences.Add(conf);
                    }

                    string caption = tokenizer.Decode(generatedTokens).Trim();
                    double avgConf = confidences.Count > 0 ? confidences.Average() : 0.0;

                    Console.WriteLine(new string('-', 50));
                    Console.WriteLine($"Итоговое ОПИСАНИЕ картинки:\n>>> {caption}");
                    Console.WriteLine($"Средняя уверенность: {avgConf:F2}%");
                    Console.WriteLine(new string('-', 50));
                }

                JITProgramCache.ClearCache();
                Console.ReadLine();
            }
            finally
            {
                vk.DestroyInstance(instance, null);
            }
        }

    
private static double[] NonlinearAmplifierForward(double[] array, double alpha = 1.2, double T = 200.0)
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