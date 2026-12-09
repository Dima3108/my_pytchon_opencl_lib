using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ParquetSharp;

namespace TrainImageToText
{
    public record ImageCaptionSample(byte[] ImageBytes, string[] Captions);

    public static class Flickr8kParquetLoader
    {
        public static List<ImageCaptionSample> LoadSplit(string datasetDir, string prefix = "train-")
        {
            var files = Directory.GetFiles(datasetDir, $"{prefix}*.parquet").OrderBy(f => f).ToArray();
            if (files.Length == 0)
                throw new FileNotFoundException($"Не найдены файлы {prefix}*.parquet в папке {datasetDir}");

            var samples = new List<ImageCaptionSample>();

            foreach (var file in files)
            {
                Console.WriteLine($"Чтение Parquet: {Path.GetFileName(file)}...");
                using var reader = new ParquetFileReader(file);
                var schema = reader.FileMetaData.Schema;

                // Находим индекс колонки bytes (обычно "image.bytes" или "bytes")
                int bytesColIdx = -1;
                var capColIndices = new List<int>();

                for (int c = 0; c < schema.NumColumns; c++)
                {
                    string colName = schema.Column(c).Name;
                    if (colName.Equals("bytes", StringComparison.OrdinalIgnoreCase))
                        bytesColIdx = c;
                    else if (colName.StartsWith("caption", StringComparison.OrdinalIgnoreCase)
                          || colName.Equals("text", StringComparison.OrdinalIgnoreCase))
                        capColIndices.Add(c);
                }

                if (bytesColIdx < 0)
                    throw new InvalidDataException($"В файле {file} не найдена колонка bytes.");

                for (int g = 0; g < reader.FileMetaData.NumRowGroups; g++)
                {
                    using var groupReader = reader.RowGroup(g);
                    int rowCount = (int)groupReader.MetaData.NumRows;

                    byte[][] rawBytes = groupReader.Column(bytesColIdx).LogicalReader<byte[]>().ReadAll(rowCount);

                    var capArrays = new string[capColIndices.Count][];
                    for (int i = 0; i < capColIndices.Count; i++)
                    {
                        capArrays[i] = groupReader.Column(capColIndices[i]).LogicalReader<string>().ReadAll(rowCount);
                    }

                    for (int r = 0; r < rowCount; r++)
                    {
                        var caps = new string[capArrays.Length];
                        for (int i = 0; i < capArrays.Length; i++)
                            caps[i] = capArrays[i][r] ?? string.Empty;

                        samples.Add(new ImageCaptionSample(rawBytes[r], caps));
                    }
                }
            }

            Console.WriteLine($"Загружено изображений ({prefix}): {samples.Count}");
            return samples;
        }
    }
}

