using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using cstorchvk.io;

namespace DatasetPacker
{
    public sealed record RawManifestRecord(string ImagePath, string ResponseText, string TaskType);
    public sealed record BinarizedClassItem(string ImagePath, int[] PromptTokens, int[] AnswerTokens);

    public static class ProgramFaza2
    {
        public static void MainFaza2(string[] args)
        {
            string manifestsDir = @"C:\LLModels\ImageToTextDatasets\manifests";
            string bpeJsonPath = Path.Combine(manifestsDir, "multimodal_HYBSPEED.json");
            string outputBinPath = Path.Combine(manifestsDir, "final_dataset_v2.bin");

            int kQuota = 15000;
            int imageSize = 448;
            int patchSize = 16;
            int rawPatchCount = (imageSize / patchSize) * (imageSize / patchSize); // 784
            int patchElemsPerImg = rawPatchCount * patchSize * patchSize * 3;      // 602 112

            string[] inputFiles =
            {
                Path.Combine(manifestsDir, "captcha_10k.jsonl"),
                Path.Combine(manifestsDir, "real_html.jsonl"),
                Path.Combine(manifestsDir, "flickr30k.jsonl"),
                Path.Combine(manifestsDir, "synthetic.jsonl"),
                Path.Combine(manifestsDir,"charts_vqa.jsonl"),
                Path.Combine(manifestsDir,"chat_translation.jsonl"),
                Path.Combine(manifestsDir,"table_vqa.jsonl")
            };

            if (!File.Exists(bpeJsonPath))
                throw new FileNotFoundException($"Не найден обученный BPE словарь: {bpeJsonPath}");

            // 1. Загружаем словарь и бинаризуем промпты вопросов один раз
            Console.WriteLine("1. Загрузка BPE-словаря...");
            var tokenizer = new HybridSeedTokenizer();
            tokenizer.LoadFromJson(bpeJsonPath);
            int bosId = tokenizer.SpecialTokens["[BOS]"];
            int eosId = tokenizer.SpecialTokens["[EOS]"];

            int[] ocrPromptIds = new[] { bosId }.Concat(tokenizer.EncodeNoPacket("Read text: ")).ToArray();
            int[] captionPromptIds = new[] { bosId }.Concat(tokenizer.EncodeNoPacket("Describe image: ")).ToArray();
            int[] userPromptIds = new[] { bosId }.Concat(tokenizer.EncodeNoPacket("User request: ")).ToArray();
            var rng = new Random(42);
            var sw = Stopwatch.StartNew();

            // 2. Считываем до K строк из каждого класса и бинаризуем (Вопрос + Ответ) в ОЗУ
            int numClasses = inputFiles.Length;
            var classPools = new BinarizedClassItem[numClasses][];

            for (int c = 0; c < numClasses; c++)
            {
                string file = inputFiles[c];
                if (!File.Exists(file))
                {
                    Console.WriteLine($"   [WARN] Файл пропущен: {file}");
                    classPools[c] = Array.Empty<BinarizedClassItem>();
                    continue;
                }

                Console.WriteLine($"2.{c + 1}. Чтение до K={kQuota} строк из {Path.GetFileName(file)}...");
                var rawRecords = ReadUpToKRecords(file, kQuota, rng);

                var binarized = new BinarizedClassItem[rawRecords.Count];
                Parallel.For(0, rawRecords.Count, i =>
                {
                    var rec = rawRecords[i];
                    int[] promptTokens = rec.TaskType.Equals("ocr", StringComparison.OrdinalIgnoreCase)
                        ? ocrPromptIds
                        : captionPromptIds;
                    if (rec.TaskType.Equals("user", StringComparison.OrdinalIgnoreCase))
                    {
                        promptTokens = userPromptIds;
                    }

                    int[] encoded = tokenizer.EncodeNoPacket(rec.ResponseText);
                    int[] answerWithEos = new int[encoded.Length + 1];
                    Array.Copy(encoded, 0, answerWithEos, 0, encoded.Length);
                    answerWithEos[^1] = eosId;

                    binarized[i] = new BinarizedClassItem(rec.ImagePath, promptTokens, answerWithEos);
                });

                classPools[c] = binarized;
                Console.WriteLine($"   В ОЗУ загружено элементов [{Path.GetFileNameWithoutExtension(file)}]: {binarized.Length}");
            }

            // 3. Формируем перемешанный план записей по квотам
            int[] quotas = new int[numClasses];
            int[] cursors = new int[numClasses];
            var schedule = new List<BinarizedClassItem>();

            for (int c = 0; c < numClasses; c++)
                if (classPools[c].Length > 0) quotas[c] = kQuota;

            while (true)
            {
                var activeClasses = new List<int>(numClasses);
                for (int c = 0; c < numClasses; c++)
                    if (quotas[c] > 0 && classPools[c].Length > 0) activeClasses.Add(c);

                if (activeClasses.Count == 0) break;

                int chosenClass = activeClasses[rng.Next(activeClasses.Count)];
                var pool = classPools[chosenClass];
                int chunkSize = Math.Min(rng.Next(1, 11), quotas[chosenClass]);

                for (int step = 0; step < chunkSize; step++)
                {
                    int elemIdx = cursors[chosenClass] < pool.Length ? cursors[chosenClass] : rng.Next(pool.Length);
                    cursors[chosenClass]++;
                    var item = pool[elemIdx];
                    if (File.Exists(item.ImagePath))
                        schedule.Add(item);

                    quotas[chosenClass]--;
                }
            }

            long totalRecords = schedule.Count;
            Console.WriteLine($"\n3. Упаковка {totalRecords:N0} бинарных записей в {outputBinPath}...");

            // 4. Записываем заголовок, резервируем место под таблицу смещений и пишем бинарные блоки
            using var fs = new FileStream(outputBinPath, FileMode.Create, FileAccess.Write, FileShare.None, bufferSize: 4 * 1024 * 1024);
            using var bw = new BinaryWriter(fs, Encoding.UTF8);

            bw.Write(Encoding.ASCII.GetBytes("VLM_BIN1")); // 8 байт
            bw.Write(totalRecords);                        // 8 байт
            bw.Write(imageSize);                           // 4 байта
            bw.Write(patchSize);                           // 4 байта
            bw.Write(patchElemsPerImg);                    // 4 байта
            bw.Write(0);                                   // 4 байта резерв

            long indexTablePos = fs.Position;
            long[] offsets = new long[totalRecords];
            // Резервируем место под таблицу смещений
            fs.Position = indexTablePos + totalRecords * sizeof(long);

            var swWrite = Stopwatch.StartNew();
            byte[] patchQuantized = new byte[patchElemsPerImg];

            for (long i = 0; i < totalRecords; i++)
            {
                offsets[i] = fs.Position;
                var item = schedule[(int)i];

                // 1. Пишем токены вопроса (Prompt)
                bw.Write(item.PromptTokens.Length);
                byte[] promptBytes = new byte[item.PromptTokens.Length * sizeof(int)];
                Buffer.BlockCopy(item.PromptTokens, 0, promptBytes, 0, promptBytes.Length);
                bw.Write(promptBytes);

                // 2. Пишем токены ответа (Answer + [EOS])
                bw.Write(item.AnswerTokens.Length);
                byte[] answerBytes = new byte[item.AnswerTokens.Length * sizeof(int)];
                Buffer.BlockCopy(item.AnswerTokens, 0, answerBytes, 0, answerBytes.Length);
                bw.Write(answerBytes);

                // 3. Нарезаем картинку в патчи и упаковываем [-1..1] -> byte [0..255] (602 КБ на картинку)
                // Вместо ExtractPatchesFromFile + 602 КБ сырых байт:
                byte[] resizedJpeg = ResizeImageToJpegBytes(item.ImagePath, imageSize, quality: 92);
                bw.Write(resizedJpeg.Length); // 4 байта — длина сжатого JPEG
                bw.Write(resizedJpeg);        // ~40-60 КБ вместо 602 КБ!


                if ((i + 1) % 500 == 0 || (i + 1) == totalRecords)
                {
                    double speed = (i + 1) / Math.Max(swWrite.Elapsed.TotalSeconds, 1e-6);
                    Console.Write($"\r   Упаковано: {i + 1:N0} / {totalRecords:N0} ({speed:F1} зап/сек)   ");
                }
            }

            // Возвращаемся в начало и записываем готовую таблицу смещений
            bw.Flush();
            fs.Position = indexTablePos;
            for (long i = 0; i < totalRecords; i++)
                bw.Write(offsets[i]);
            bw.Flush();

            double finalGb = fs.Length / (1024.0 * 1024.0 * 1024.0);
            Console.WriteLine($"\n\nГотово за {sw.Elapsed.TotalSeconds:F1} сек! Размер {outputBinPath}: {finalGb:F2} ГБ");
        }
        private static unsafe byte[] ResizeImageToJpegBytes(string imagePath, int targetSize, int quality = 92)
        {
            byte[] srcFileBytes = File.ReadAllBytes(imagePath);
            var decoded = StbImageSharp.ImageResult.FromMemory(srcFileBytes, StbImageSharp.ColorComponents.RedGreenBlue);
            byte[] rgb = decoded.Data;

            if (decoded.Width != targetSize || decoded.Height != targetSize)
            {
                byte[] resized = new byte[targetSize * targetSize * 3];
                fixed (byte* pSrc = rgb)
                fixed (byte* pDst = resized)
                {
                    StbImageResizeSharp.StbImageResize.stbir_resize_uint8(
                        pSrc, decoded.Width, decoded.Height, 0,
                        pDst, targetSize, targetSize, 0, 3);
                }
                rgb = resized;
            }

            using var ms = new MemoryStream(65536);
            var writer = new StbImageWriteSharp.ImageWriter();
            writer.WriteJpg(rgb, targetSize, targetSize, StbImageWriteSharp.ColorComponents.RedGreenBlue, ms, quality);
            return ms.ToArray();
        }

        private static List<RawManifestRecord> ReadUpToKRecords(string jsonlPath, int k, Random rng)
        {
            var reservoir = new List<RawManifestRecord>(k);
            int seen = 0;
            using var reader = new StreamReader(jsonlPath, Encoding.UTF8);
            while (!reader.EndOfStream)
            {
                string? line = reader.ReadLine();
                if (string.IsNullOrWhiteSpace(line)) continue;
                try
                {
                    var rec = JsonSerializer.Deserialize<RawManifestRecord>(line);
                    if (rec == null || string.IsNullOrWhiteSpace(rec.ImagePath) || string.IsNullOrWhiteSpace(rec.ResponseText))
                        continue;

                    if (seen < k) reservoir.Add(rec);
                    else
                    {
                        int j = rng.Next(seen + 1);
                        if (j < k) reservoir[j] = rec;
                    }
                    seen++;
                }
                catch { }
            }
            return reservoir;
        }
    }
}
