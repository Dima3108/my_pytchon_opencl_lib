using cstorchvk.io;
using DatasetPacker;
using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace DatasetBuilder
{
    public sealed record DatasetRecord(
        string ImagePath,
        string ResponseText,
        string TaskType // "ocr" (извлечение текста) или "caption" (генерация описания)
    );

    internal static class Program
    {
        private static readonly HashSet<string> ImageExtensions = new(StringComparer.OrdinalIgnoreCase)
        {
            ".jpg", ".jpeg", ".png", ".webp", ".bmp"
        };

        private static readonly JsonSerializerOptions JsonLineOptions = new()
        {
            WriteIndented = false,
            Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping // Сохраняем кириллицу читаемой без \uXXXX
        };

        static void Main()
        {
             ProgramFaza2.MainFaza2(null);
            //Task.Run(async () => await ProgramFaza2.MainFaza2(null)).Wait();
          return;
            string rootDir = @"C:\LLModels\ImageToTextDatasets";
            string captchaDir = Path.Combine(rootDir, "captcha_10k");
            string realHtmlDir = Path.Combine(rootDir, "real_html");
            string flickr30Dir = Path.Combine(rootDir, "flickr30k-images");
            string synteticDir= Path.Combine(rootDir, "synthetic_data");

            string outManifestDir = Path.Combine(rootDir, "manifests");
            Directory.CreateDirectory(outManifestDir);

            string captchaJsonl = Path.Combine(outManifestDir, "captcha_10k.jsonl");
            string realHtmlJsonl = Path.Combine(outManifestDir, "real_html.jsonl");
            string flickr30Jsonl = Path.Combine(outManifestDir, "flickr30k.jsonl");
            string syntheticJsonl = Path.Combine(outManifestDir, "synthetic.jsonl");

            string corpusTxtPath = Path.Combine(outManifestDir, "HYBSPEED_corpus.txt");
            string bpeJsonPath = Path.Combine(outManifestDir, "multimodal_HYBSPEED.json");

            var sw = Stopwatch.StartNew();
            var allTextsForCorpus = new List<string>();

            // 1. Обработка папки captcha_10k (.txt -> ocr, .otxt -> caption)
            /*Console.WriteLine("1. Сканирование директории captcha_10k...");
            var captchaRecords = ScanFolderWithTxtAndOtxt(captchaDir);
            SaveJsonl(captchaJsonl, captchaRecords);
            allTextsForCorpus.AddRange(captchaRecords.Select(r => r.ResponseText));
            Console.WriteLine($"   Сохранено записей в {Path.GetFileName(captchaJsonl)}: {captchaRecords.Count}");*/


            // 2. Обработка папки real_html (.txt -> ocr, .otxt -> caption)
            /*Console.WriteLine("2. Сканирование директории real_html...");
            var realHtmlRecords = ScanFolderWithTxtAndOtxt(realHtmlDir);
            SaveJsonl(realHtmlJsonl, realHtmlRecords);
            allTextsForCorpus.AddRange(realHtmlRecords.Select(r => r.ResponseText));
            Console.WriteLine($"   Сохранено записей в {Path.GetFileName(realHtmlJsonl)}: {realHtmlRecords.Count}");*/
            int t = 0;
            string[] inpNames = { captchaDir, realHtmlDir, synteticDir };
            string[] outNames = { captchaJsonl, realHtmlJsonl, syntheticJsonl };
            for (; t < inpNames.Length; t++)
            {
                Console.WriteLine($"{t+1}. Сканирование директории {inpNames[t]} ...");
  var records = ScanFolderWithTxtAndOtxt(inpNames[t]);
allTextsForCorpus.AddRange(records.Select(r => r.ResponseText));
                if (!File.Exists(Path.GetFileName(outNames[t])))
                {
                  
                    SaveJsonl(outNames[t], records);
                    
                    Console.WriteLine($"   Сохранено записей в {Path.GetFileName(outNames[t])}: {records.Count}");
                }
            }
            string[] InpNamesCustom = { "table_vqa", "charts_vqa", "chat_translation" };
            foreach(string name in InpNamesCustom)
            {
                string out_name_ = Path.Combine(outManifestDir, name+".jsonl");
   var records = ScanFolderWithTxtAndOtxtCustomLabel(Path.Combine(rootDir, name), "user");
  allTextsForCorpus.AddRange(records.Select(r => r.ResponseText));
                if (!File.Exists(out_name_))
                {

                    SaveJsonl(out_name_, records);
                    Console.WriteLine($"   Сохранено записей в {Path.GetFileName(out_name_)}: {records.Count}");
                }
            }
            t += 1;
            // 3. Обработка flickr30k-images (все записи из CSV -> caption)
            Console.WriteLine($"{t++}. Сканирование директории flickr30k-images...");
            var flickrRecords = LoadFlickr30kToRecords(flickr30Dir);
           
            allTextsForCorpus.AddRange(flickrRecords.Select(r => r.ResponseText));
            if (!File.Exists(Path.GetFileName(flickr30Jsonl)))
            {
                SaveJsonl(flickr30Jsonl, flickrRecords);
                Console.WriteLine($"   Сохранено записей в {Path.GetFileName(flickr30Jsonl)}: {flickrRecords.Count}");
            }
            // 4. Сохраняем общий текстовый корпус bpe_corpus.txt
            Console.WriteLine($"\n{t++}. Формирование общего текстового корпуса для BPE...");
            File.WriteAllLines(corpusTxtPath, allTextsForCorpus, Encoding.UTF8);
            string fullCorpusText = string.Join("\n", allTextsForCorpus);
            Console.WriteLine($"   Записано строк: {allTextsForCorpus.Count} ({new FileInfo(corpusTxtPath).Length / 1024.0 / 1024.0:F2} МБ)");

            int TOP_N = 190;
            // 5. Отбор топ-150 русских и топ-150 английских слов по всем директориям
            Console.WriteLine($"\n{t++}. Поиск топ-{TOP_N} русских и топ-{TOP_N} английских слов...");
            var topRuWords = ExtractTopWordsByRegex(fullCorpusText, @"[а-яё\-]{2,}", topN: TOP_N);
            var topEnWords = ExtractTopWordsByRegex(fullCorpusText, @"[a-z\-]{2,}", topN: TOP_N);

            Console.WriteLine($"   Топ-10 RU: {string.Join(", ", topRuWords.Take(10))}");
            Console.WriteLine($"   Топ-10 EN: {string.Join(", ", topEnWords.Take(10))}");

            // 6. Обучение единого BPE-словаря (vocabSize = 5500)
            int VOCAB_SIZE = 6000;
            Console.WriteLine($"\n{t++}. Обучение двуязычного {nameof(HybridSeedTokenizer)}-словаря (vocabSize = {VOCAB_SIZE})...");
            //var tokenizer = new CustomBPETokenizer(vocabSize: VOCAB_SIZE, initDefaultCodeTokens: false);
            var tokenizer = new HybridSeedTokenizer(VOCAB_SIZE);

            /* tokenizer.AddPredefinedTokens(topRuWords);
             tokenizer.AddPredefinedTokens(topEnWords);*/
            tokenizer.AddSeedWords(topEnWords);
            tokenizer.AddSeedWords(topRuWords);
            List<string> other_keys = new List<string>(new string[] {"0","1","2","3","4","5","6","7","8","9"," " });
            for(int I = 0; I < 11; I++)
            {
                other_keys.Add("." + other_keys[I]);
            }
            foreach(string s in new string[]{"{","}","[","]","(",")" })
            {
                other_keys.Add(s);
            }
            tokenizer.AddSeedWords(other_keys);

            tokenizer.TrainFromFile(corpusTxtPath, onProgressPercent: pct => Console.Write($"\r   Прогресс BPE: {pct}%"));
            Console.WriteLine();

            tokenizer.SaveToJson(bpeJsonPath);
            Console.WriteLine($"\nЭтап 1 завершён за {sw.Elapsed.TotalSeconds:F2} сек!");
            Console.WriteLine($"Словарь сохранён: {bpeJsonPath} (размер: {tokenizer.VocabSize})");
        }

        /// <summary>
        /// Сопоставляет каждую картинку в папке с файлами {имя}.txt (ocr) и {имя}.otxt (caption).
        /// Корректно обрабатывает случаи, когда есть только .txt, только .otxt или оба сразу.
        /// </summary>
        private static List<DatasetRecord> ScanFolderWithTxtAndOtxt(string dirPath)
        {
            var records = new List<DatasetRecord>();
            if (!Directory.Exists(dirPath))
            {
                Console.WriteLine($"   [WARN] Папка не найдена: {dirPath}");
                return records;
            }

            // Группируем все файлы в директории по имени без расширения (без учёта регистра .JPG/.jpg)
            var allFiles = Directory.GetFiles(dirPath, "*.*", SearchOption.TopDirectoryOnly);
            var groupedByBaseName = new Dictionary<string, (string? ImgPath, string? TxtPath, string? OtxtPath)>(
                StringComparer.OrdinalIgnoreCase);

            foreach (var file in allFiles)
            {
                string ext = Path.GetExtension(file);
                string baseName = Path.GetFileNameWithoutExtension(file);

                groupedByBaseName.TryGetValue(baseName, out var entry);

                if (ImageExtensions.Contains(ext))
                    entry.ImgPath = file;
                else if (ext.Equals(".txt", StringComparison.OrdinalIgnoreCase))
                    entry.TxtPath = file;
                else if (ext.Equals(".otxt", StringComparison.OrdinalIgnoreCase))
                    entry.OtxtPath = file;

                groupedByBaseName[baseName] = entry;
            }

            foreach (var kv in groupedByBaseName.OrderBy(k => k.Key, StringComparer.OrdinalIgnoreCase))
            {
                var (imgPath, txtPath, otxtPath) = kv.Value;
                if (string.IsNullOrEmpty(imgPath)) continue;

                // 1. Извлечение текста (.txt -> "ocr")
                if (!string.IsNullOrEmpty(txtPath) && File.Exists(txtPath))
                {
                    string text = File.ReadAllText(txtPath, Encoding.UTF8).Trim();
                    if (!string.IsNullOrWhiteSpace(text))
                    {
                        records.Add(new DatasetRecord(imgPath, text, "ocr"));
                    }
                }

                // 2. Генерация описания (.otxt -> "caption")
                if (!string.IsNullOrEmpty(otxtPath) && File.Exists(otxtPath))
                {
                    string desc = File.ReadAllText(otxtPath, Encoding.UTF8).Trim();
                    if (!string.IsNullOrWhiteSpace(desc))
                    {
                        records.Add(new DatasetRecord(imgPath, desc, "caption"));
                    }
                }
            }

            return records;
        }
        /// <summary>
        /// Сопоставляет каждую картинку в папке с файлами {имя}.txt (ocr) и {имя}.otxt (caption).
        /// Корректно обрабатывает случаи, когда есть только .txt, только .otxt или оба сразу.
        /// </summary>
        private static List<DatasetRecord> ScanFolderWithTxtAndOtxtCustomLabel(string dirPath,string label)
        {
            var records = new List<DatasetRecord>();
            if (!Directory.Exists(dirPath))
            {
                Console.WriteLine($"   [WARN] Папка не найдена: {dirPath}");
                return records;
            }

            // Группируем все файлы в директории по имени без расширения (без учёта регистра .JPG/.jpg)
            var allFiles = Directory.GetFiles(dirPath, "*.*", SearchOption.TopDirectoryOnly);
            var groupedByBaseName = new Dictionary<string, (string? ImgPath, string? TxtPath, string? OtxtPath)>(
                StringComparer.OrdinalIgnoreCase);

            foreach (var file in allFiles)
            {
                string ext = Path.GetExtension(file);
                string baseName = Path.GetFileNameWithoutExtension(file);

                groupedByBaseName.TryGetValue(baseName, out var entry);

                if (ImageExtensions.Contains(ext))
                    entry.ImgPath = file;
                else if (ext.Equals(".txt", StringComparison.OrdinalIgnoreCase))
                    entry.TxtPath = file;
                

                groupedByBaseName[baseName] = entry;
            }

            foreach (var kv in groupedByBaseName.OrderBy(k => k.Key, StringComparer.OrdinalIgnoreCase))
            {
                var (imgPath, txtPath, otxtPath) = kv.Value;
                if (string.IsNullOrEmpty(imgPath)) continue;

                // 1. Извлечение текста (.txt -> "ocr")
                if (!string.IsNullOrEmpty(txtPath) && File.Exists(txtPath))
                {
                    string text = File.ReadAllText(txtPath, Encoding.UTF8).Trim();
                    if (!string.IsNullOrWhiteSpace(text))
                    {
                        records.Add(new DatasetRecord(imgPath, text, label));
                    }
                }

                
            }

            return records;
        }
        /// <summary>
        /// Читает flickr_annotations_30k.csv и формирует записи с TaskType = "caption".
        /// </summary>
        private static List<DatasetRecord> LoadFlickr30kToRecords(string flickrRootDir)
        {
            var records = new List<DatasetRecord>();
            string csvPath = Path.Combine(flickrRootDir, "flickr_annotations_30k.csv");
            string imagesSubDir = Path.Combine(flickrRootDir, "flickr30k-images");
            if (!Directory.Exists(imagesSubDir)) imagesSubDir = flickrRootDir;

            if (!File.Exists(csvPath))
            {
                Console.WriteLine($"   [WARN] Не найден CSV Flickr30k: {csvPath}");
                return records;
            }

            using var reader = new StreamReader(csvPath, Encoding.UTF8);
            reader.ReadLine(); // Пропускаем заголовок

            while (!reader.EndOfStream)
            {
                string? line = reader.ReadLine();
                if (string.IsNullOrWhiteSpace(line)) continue;

                var cols = ParseCsvLine(line);
                if (cols.Count < 4) continue;

                string rawJson = cols[0];
                string split = cols[2].Trim();
                string fileName = cols[3].Trim();

                if (!split.Equals("train", StringComparison.OrdinalIgnoreCase))
                    continue;

                string fullImgPath = Path.Combine(imagesSubDir, fileName);
                if (!File.Exists(fullImgPath)) continue;

                try
                {
                    var captions = JsonSerializer.Deserialize<string[]>(rawJson);
                    if (captions == null) continue;

                    foreach (var cap in captions)
                    {
                        if (!string.IsNullOrWhiteSpace(cap))
                        {
                            records.Add(new DatasetRecord(fullImgPath, cap.Trim(), "caption"));
                            //Используйте код с осторожностью.
}
                    }
                }
                catch { }
            }
            return records;
        }
        private static List<string> ExtractTopWordsByRegex(string text, string pattern, int topN)
        {
            var matches = Regex.Matches(text.ToLowerInvariant(), pattern);
            var counts = new Dictionary<string, int>();
            foreach (Match m in matches)
            {
                counts.TryGetValue(m.Value, out int c);
                counts[m.Value] = c + 1;
            }
            return counts
            .OrderByDescending(kv => kv.Value)
            .Take(topN)
            .Select(kv => kv.Key)
            .ToList();
        }
        /// 
        /// Балансирует строки перед обучением BPE, чтобы 145 000 строк Flickr30k не вытеснили
        /// русские тексты и технические термины из real_html (их 150 штук, но длинных).
        /// 
        private static List<string> BuildBalancedBpeLines(
        List<DatasetRecord> captcha,
        List<DatasetRecord> realHtml,
        List<DatasetRecord> flickr)
        {
            var lines = new List<string>();
            // Повторяем real_html 25 раз при подсчёте BPE-пар, чтобы кириллица и IT-термины получили честную долю в словаре
            for (int r = 0; r < 25; r++)
                lines.AddRange(realHtml.Select(x => x.ResponseText));
            lines.AddRange(captcha.Select(x => x.ResponseText));
            lines.AddRange(flickr.Select(x => x.ResponseText));
            return lines;
        }
        private static void SaveJsonl(string path, List<DatasetRecord> records)
        {
            using var writer = new StreamWriter(path, append: false, Encoding.UTF8);
            foreach (var rec in records)
            {
                writer.WriteLine(JsonSerializer.Serialize(rec, JsonLineOptions));
            }
        }
        private static List<string> ParseCsvLine(string line)
        {
            var result = new List<string>(5);
            bool inQuotes = false;
            int start = 0;
            for (int i = 0; i < line.Length; i++)
            {
                if (line[i] == '"')
                {
                    if (inQuotes && i + 1 < line.Length && line[i + 1] == '"') i++;
                    else inQuotes = !inQuotes;
                }
                else if (line[i] == ',' && !inQuotes)
                {
                    result.Add(UnquoteField(line.Substring(start, i - start)));
                    start = i + 1;
                }
            }
            result.Add(UnquoteField(line.Substring(start)));
            return result;
        }
        private static string UnquoteField(string field)
        {
            field = field.Trim();
            if (field.Length >= 2 && field[0] == '"' && field[^1] == '"')
                return field.Substring(1, field.Length - 2).Replace("\"\"", "\"");
            return field;
        }

    }
}