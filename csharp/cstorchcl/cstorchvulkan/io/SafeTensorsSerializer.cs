using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using cstorchvk.core;

namespace cstorchvk.io
{
    public static class SafeTensorsSerializer
    {
        private class TensorMeta
        {
            [JsonPropertyName("dtype")]
            public string Dtype { get; set; } = "F32";

            [JsonPropertyName("shape")]
            public int[] Shape { get; set; } = Array.Empty<int>();

            [JsonPropertyName("data_offsets")]
            public long[] DataOffsets { get; set; } = new long[2];
        }

        /// <summary>
        /// Собирает тензоры со всех GPU в VirtualDevice и сохраняет их в стандартный файл .safetensors.
        /// </summary>
        public static void Save(string filePath, IEnumerable<Tensor> tensors, bool saveAsFloat16 = false)
        {
            if (string.IsNullOrWhiteSpace(filePath)) throw new ArgumentNullException(nameof(filePath));
            if (tensors == null) throw new ArgumentNullException(nameof(tensors));

            var tensorList = tensors.Where(t => t != null).ToList();
            if (tensorList.Count == 0)
                throw new ArgumentException("Список тензоров для сохранения пуст.");

            var headerDict = new Dictionary<string, TensorMeta>(tensorList.Count);
            var binaryChunks = new List<byte[]>(tensorList.Count);
            long currentOffset = 0;

            string targetDtype = saveAsFloat16 ? "F16" : "F32";

            foreach (var tensor in tensorList)
            {
                if (headerDict.ContainsKey(tensor.TensorID))
                    throw new InvalidOperationException($"Дублирующееся имя тензора при сохранении: '{tensor.TensorID}'.");

                byte[] rawBytes;

                if (saveAsFloat16)
                {
                    // Скачиваем со всех GPU (при необходимости конвертируя в Half)
                    Half[] halfData = HostReturner.ToCpuHalf(tensor);
                    rawBytes = MemoryMarshal.AsBytes(halfData.AsSpan()).ToArray();
                }
                else
                {
                    // Скачиваем со всех GPU в float[]
                    float[] floatData = HostReturner.ToCpu(tensor);
                    rawBytes = MemoryMarshal.AsBytes(floatData.AsSpan()).ToArray();
                }

                long endOffset = currentOffset + rawBytes.Length;

                headerDict[tensor.TensorID] = new TensorMeta
                {
                    Dtype = targetDtype,
                    Shape = (int[])tensor.Shape.Clone(),
                    DataOffsets = new long[] { currentOffset, endOffset }
                };

                binaryChunks.Add(rawBytes);
                currentOffset = endOffset;
            }

            // Сериализуем JSON-заголовок в UTF-8
            string jsonString = JsonSerializer.Serialize(headerDict);
            byte[] jsonBytes = Encoding.UTF8.GetBytes(jsonString);

            // По спецификации SafeTensors заголовок рекомендуется выравнивать до кратного 8 байтам пробелами (0x20)
            int padding = (8 - (jsonBytes.Length % 8)) % 8;
            ulong totalHeaderLen = (ulong)(jsonBytes.Length + padding);

            string? dir = Path.GetDirectoryName(filePath);
            if (!string.IsNullOrEmpty(dir) && !Directory.Exists(dir))
                Directory.CreateDirectory(dir);

            using var fs = new FileStream(filePath, FileMode.Create, FileAccess.Write, FileShare.None);
            using var writer = new BinaryWriter(fs);

            // 1. Записываем 8-байтовую длину заголовка (Little-Endian)
            writer.Write(totalHeaderLen);

            // 2. Записываем JSON + выравнивающие пробелы
            writer.Write(jsonBytes);
            for (int i = 0; i < padding; i++)
                writer.Write((byte)0x20);

            // 3. Записываем бинарные буферы всех тензоров
            foreach (var chunk in binaryChunks)
                writer.Write(chunk);
        }

        /// <summary>
        /// Загружает веса из файла .safetensors и распределяет их по GPU в переданные тензоры модели (по TensorID).
        /// </summary>
        public static void Load(string filePath, IEnumerable<Tensor> targetTensors, bool strict = true)
        {
            if (!File.Exists(filePath))
                throw new FileNotFoundException($"Файл весов не найден: {filePath}");

            var targetMap = targetTensors
                .Where(t => t != null)
                .ToDictionary(t => t.TensorID, t => t);

            using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read);
            using var reader = new BinaryReader(fs);

            // 1. Читаем длину заголовка (8 байт)
            if (fs.Length < 8)
                throw new InvalidDataException("Поврежденный файл .safetensors (меньше 8 байт).");

            ulong headerLen = reader.ReadUInt64();
            if ((long)headerLen > fs.Length - 8)
                throw new InvalidDataException("Некорректная длина заголовка в файле .safetensors.");

            // 2. Парсим JSON-заголовок
            byte[] headerBytes = reader.ReadBytes((int)headerLen);
            string headerJson = Encoding.UTF8.GetString(headerBytes).TrimEnd();

            using var doc = JsonDocument.Parse(headerJson);
            long dataStartBase = 8 + (long)headerLen;

            var loadedNames = new HashSet<string>();

            foreach (var prop in doc.RootElement.EnumerateObject())
            {
                string tensorName = prop.Name;

                // Пропускаем служебный ключ "__metadata__", если файл создан в Python/HuggingFace
                if (tensorName == "__metadata__") continue;

                if (!targetMap.TryGetValue(tensorName, out var tensor))
                {
                    if (strict)
                        throw new KeyNotFoundException($"В модели отсутствует тензор '{tensorName}', найденный в файле весов.");
                    continue;
                }

                var meta = JsonSerializer.Deserialize<TensorMeta>(prop.Value.GetRawText())
                    ?? throw new InvalidDataException($"Ошибка чтения метаданных тензора '{tensorName}'.");

                // Проверяем совпадение размерностей (Shape)
                if (!tensor.Shape.SequenceEqual(meta.Shape))
                {
                    throw new InvalidOperationException(
                        $"Несовпадение формы тензора '{tensorName}': модель ожидает [{string.Join(", ", tensor.Shape)}], в файле [{string.Join(", ", meta.Shape)}].");
                }

                long startOffset = meta.DataOffsets[0];
                long endOffset = meta.DataOffsets.Last();
                int byteLength = (int)(endOffset - startOffset);

                fs.Seek(dataStartBase + startOffset, SeekOrigin.Begin);
                byte[] rawBytes = reader.ReadBytes(byteLength);

                // Загружаем данные в тензор с автоматической конвертацией F32 <-> F16 при необходимости
                if (meta.Dtype == "F32")
                {
                    float[] floatArr = MemoryMarshal.Cast<byte, float>(rawBytes.AsSpan()).ToArray();
                    HostSender.ToDevice(floatArr, tensor);
                }
                else if (meta.Dtype == "F16")
                {
                    Half[] halfArr = MemoryMarshal.Cast<byte, Half>(rawBytes.AsSpan()).ToArray();
                    HostSender.ToDevice(halfArr, tensor);
                }
                else
                {
                    throw new NotSupportedException($"Неподдерживаемый тип данных '{meta.Dtype}' для тензора '{tensorName}'.");
                }

                loadedNames.Add(tensorName);
            }

            if (strict && loadedNames.Count != targetMap.Count)
            {
                var missing = targetMap.Keys.Except(loadedNames);
                throw new InvalidOperationException($"В файле весов отсутствуют параметры модели: {string.Join(", ", missing)}");
            }
        }
    }
}
