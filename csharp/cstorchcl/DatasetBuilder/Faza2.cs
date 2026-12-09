using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Threading.Tasks;
using cstorchvk.io;

namespace DatasetPacker
{
    public sealed record RawManifestRecord(string ImagePath, string ResponseText, string TaskType);

    public sealed record BinarizedClassItem(string ImagePath, string TokensBase64, string TaskType);

    public sealed record FinalDatasetRow(
        string ImageBase64,
        string TokensBase64,
        string TaskType // "ocr" или "caption"
    );

    public static class ProgramFaza2
    {
        private static readonly JsonSerializerOptions JsonLineOptions = new()
        {
            WriteIndented = false,
            Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping
        };

      public  static async Task MainFaza2(string[] args)
        {
            if (args == null)
                args = new string[0];
            string manifestsDir = @"C:\LLModels\ImageToTextDatasets\manifests";
            string bpeJsonPath = Path.Combine(manifestsDir, "multimodal_bpe.json");
            string outputJsonlPath = Path.Combine(manifestsDir, "final_dataset.jsonl");

            int kQuota = args.Length > 0 && int.TryParse(args[0], out int parsedK) ? parsedK : 14000;
            kQuota = 20000;
            string[] inputFiles =
            {
                Path.Combine(manifestsDir, "captcha_10k.jsonl"),
                Path.Combine(manifestsDir, "real_html.jsonl"),
                Path.Combine(manifestsDir, "flickr30k.jsonl"),
                 Path.Combine(manifestsDir, "synthetic.jsonl"),
            };

            if (!File.Exists(bpeJsonPath))
                throw new FileNotFoundException($"Не найден обученный BPE словарь: {bpeJsonPath}");

            // 1. Загружаем обученный двуязычный BPE-словарь
            Console.WriteLine("1. Загрузка BPE-словаря...");
            var tokenizer = new CustomBPETokenizer();
            tokenizer.LoadFromJson(bpeJsonPath);
            int eosId = tokenizer.SpecialTokens["[EOS]"];

            var rng = new Random(42);
            var sw = Stopwatch.StartNew();

            // 2. Считываем не более K строк из каждого jsonl файла и бинаризуем в свой массив в ОЗУ
            int numClasses = inputFiles.Length;
            var classPools = new BinarizedClassItem[numClasses][];

            for (int c = 0; c < numClasses; c++)
            {
                string file = inputFiles[c];
                if (!File.Exists(file))
                {
                    Console.WriteLine($"   [WARN] Файл не найден и будет пропущен: {file}");
                    classPools[c] = Array.Empty<BinarizedClassItem>();
                    continue;
                }

                Console.WriteLine($"2.{c + 1}. Чтение до K={kQuota} строк из {Path.GetFileName(file)}...");
                var rawRecords = ReadUpToKRecords(file, kQuota, rng);

                // Параллельная бинаризация откликов в ОЗУ для данного класса
                var binarized = new BinarizedClassItem[rawRecords.Count];
                Parallel.For(0, rawRecords.Count, i =>
                {
                    var rec = rawRecords[i];
                    int[] tokenIds = tokenizer.EncodeNoPacket(rec.ResponseText);

                    // Добавляем [EOS] в конец последовательности токенов
                    int[] tokensWithEos = new int[tokenIds.Length + 1];
                    Array.Copy(tokenIds, 0, tokensWithEos, 0, tokenIds.Length);
                    tokensWithEos[^1] = eosId;

                    // Переводим int[] в byte[] и кодируем в Base64
                    byte[] rawBytes = new byte[tokensWithEos.Length * sizeof(int)];
                    Buffer.BlockCopy(tokensWithEos, 0, rawBytes, 0, rawBytes.Length);
                    string tokensBase64 = Convert.ToBase64String(rawBytes);

                    binarized[i] = new BinarizedClassItem(rec.ImagePath, tokensBase64, rec.TaskType);
                });

                classPools[c] = binarized;
                Console.WriteLine($"   В ОЗУ загружено и бинаризовано элементов класса [{Path.GetFileNameWithoutExtension(file)}]: {binarized.Length}");
            }

            // 3. Инициализируем массивы квот и курсоров для каждого класса
            int[] quotas = new int[numClasses];
            int[] cursors = new int[numClasses];
            long totalPlannedRows = 0;

            for (int c = 0; c < numClasses; c++)
            {
                if (classPools[c].Length > 0)
                {
                    quotas[c] = kQuota;
                    cursors[c] = 0;
                    totalPlannedRows += kQuota;
                }
            }

            Console.WriteLine($"\n3. Старт асинхронной сборки {outputJsonlPath} (всего строк: {totalPlannedRows:N0})...");

            // 4. Цикл асинхронной записи с перемешиванием классов по квотам
            long writtenRows = 0;
            var swWrite = Stopwatch.StartNew();

            await using var writer = new StreamWriter(outputJsonlPath, append: false, Encoding.UTF8, bufferSize: 1024 * 1024);

            while (true)
            {
                // 3.1 Находим все классы с ненулевой квотой
                var activeClasses = new List<int>(numClasses);
                for (int c = 0; c < numClasses; c++)
                {
                    if (quotas[c] > 0 && classPools[c].Length > 0)
                        activeClasses.Add(c);
                }

                // 3.5 Повторяем, пока есть хотя бы 1 класс с непустой квотой
                if (activeClasses.Count == 0)
                    break;

                int chosenClass = activeClasses[rng.Next(activeClasses.Count)];
                var pool = classPools[chosenClass];
                int poolCount = pool.Length;

                // Определяем размер пачки копируемых элементов (от 1 до 10, но не больше остатка квоты)
                int chunkSize = Math.Min(rng.Next(1, 11), quotas[chosenClass]);

                for (int step = 0; step < chunkSize; step++)
                {
                    // 3.2 Если порядок элемента (i++) меньше числа записей в классе -> берём по порядку,
                    // иначе выбираем случайный индекс из [0; counts[j])
                    int elemIdx = cursors[chosenClass] < poolCount
                        ? cursors[chosenClass]
                        : rng.Next(poolCount);

                    cursors[chosenClass]++;
                    var item = pool[elemIdx];

                    // 3.3 Читаем байты картинки, кодируем в Base64 и асинхронно пишем строку в выходной файл
                    if (File.Exists(item.ImagePath))
                    {
                        byte[] imgBytes = await File.ReadAllBytesAsync(item.ImagePath);
                        string imgBase64 = Convert.ToBase64String(imgBytes);

                        var finalRow = new FinalDatasetRow(imgBase64, item.TokensBase64, item.TaskType);
                        string jsonLine = JsonSerializer.Serialize(finalRow, JsonLineOptions);
                        await writer.WriteLineAsync(jsonLine);
                    }

                    // 3.4 Уменьшаем квоту на 1 обработанный элемент
                    quotas[chosenClass]--;
                    writtenRows++;
                }

                if (writtenRows % 1000 == 0 || writtenRows == totalPlannedRows)
                {
                    double speed = writtenRows / Math.Max(swWrite.Elapsed.TotalSeconds, 1e-6);
                    Console.Write($"\r   Записано строк: {writtenRows:N0} / {totalPlannedRows:N0} ({speed:F0} стр/сек)   ");
                }
            }

            await writer.FlushAsync();

            double finalSizeMb = new FileInfo(outputJsonlPath).Length / (1024.0 * 1024.0);
            Console.WriteLine($"\n\nФаза 2 завершена за {sw.Elapsed.TotalSeconds:F2} сек!");
            Console.WriteLine($"Итоговый датасет: {outputJsonlPath} ({writtenRows:N0} строк, {finalSizeMb:F1} МБ)");
        }

        /// <summary>
        /// Считывает из файла не более K записей.
        /// Если записей в файле <= K, берёт все; если > K (как в Flickr30k), использует Reservoir Sampling,
        /// чтобы равномерно охватить весь файл, а не только его начало.
        /// </summary>
        private static List<RawManifestRecord> ReadUpToKRecords(string jsonlPath, int k, Random rng)
        {
            var reservoir = new List<RawManifestRecord>(k);
            int seen = 0;

            using var reader = new StreamReader(jsonlPath, Encoding.UTF8);
            while (!reader.EndOfStream)
            {
                string? line = reader.ReadLine();
                if (string.IsNullOrWhiteSpace(line)) continue;

                RawManifestRecord? rec;
                try
                {
                    rec = JsonSerializer.Deserialize<RawManifestRecord>(line);
                }
                catch
                {
                    continue;
                }

                if (rec == null || string.IsNullOrWhiteSpace(rec.ImagePath) || string.IsNullOrWhiteSpace(rec.ResponseText))
                    continue;

                if (seen < k)
                {
                    reservoir.Add(rec);
                }
                else
                {
                    int j = rng.Next(seen + 1);
                    if (j < k)
                        reservoir[j] = rec;
                }
                seen++;
            }

            return reservoir;
        }
    }
}
