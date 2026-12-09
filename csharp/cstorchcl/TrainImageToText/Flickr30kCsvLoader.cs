using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;

namespace TrainImageToText
{
    public record FileImageCaptionSample(string ImagePath, string[] Captions);

    public static class Flickr30kCsvLoader
    {
        public static List<FileImageCaptionSample> LoadSplit(
            string datasetDir,
            string csvFileName = "flickr_annotations_30k.csv",
            string imagesSubDir = "flickr30k-images",
            string targetSplit = "train")
        {
            string csvPath = Path.Combine(datasetDir, csvFileName);
            string imagesDir = Path.Combine(datasetDir, imagesSubDir);

            if (!File.Exists(csvPath))
                throw new FileNotFoundException($"Не найден файл аннотаций: {csvPath}");

            var samples = new List<FileImageCaptionSample>();
            using var reader = new StreamReader(csvPath);

            // Пропускаем заголовок: raw,sentids,split,filename,img_id
            string? header = reader.ReadLine();
            if (header == null) return samples;

            while (!reader.EndOfStream)
            {
                string? line = reader.ReadLine();
                if (string.IsNullOrWhiteSpace(line)) continue;

                var cols = ParseCsvLine(line);
                if (cols.Count < 4) continue;

                string rawJson = cols[0];
                string split = cols[2].Trim();
                string fileName = cols[3].Trim();

                if (!split.Equals(targetSplit, StringComparison.OrdinalIgnoreCase))
                    continue;

                string fullImgPath = Path.Combine(imagesDir, fileName);
                if (!File.Exists(fullImgPath)) continue;

                try
                {
                    var captions = JsonSerializer.Deserialize<string[]>(rawJson);
                    if (captions != null && captions.Length > 0)
                    {
                        samples.Add(new FileImageCaptionSample(fullImgPath, captions));
                    }
                }
                catch
                {
                    // Пропускаем повреждённые строки, если встретятся
                }
            }

            Console.WriteLine($"Загружено записей Flickr30k ({targetSplit}): {samples.Count}");
            return samples;
        }

        /// <summary>
        /// Корректно разбивает строку CSV с учётом экранированных двойных кавычек ("") внутри JSON-массива.
        /// </summary>
        private static List<string> ParseCsvLine(string line)
        {
            var result = new List<string>(5);
            bool inQuotes = false;
            int start = 0;

            for (int i = 0; i < line.Length; i++)
            {
                if (line[i] == '"')
                {
                    if (inQuotes && i + 1 < line.Length && line[i + 1] == '"')
                    {
                        i++; // Пропускаем экранированную кавычку ""
                    }
                    else
                    {
                        inQuotes = !inQuotes;
                    }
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
            {
                return field.Substring(1, field.Length - 2).Replace("\"\"", "\"");
            }
            return field;
        }
    }
}
