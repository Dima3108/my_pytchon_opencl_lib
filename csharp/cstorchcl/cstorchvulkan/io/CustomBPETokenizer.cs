using System;
using System.Collections;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Threading.Tasks;

namespace cstorchvk.io
{
    public sealed class ByteSequence : IEquatable<ByteSequence>
    {
        public readonly byte[] Bytes;
        private readonly int _hash;

        public ByteSequence(byte[] bytes)
        {
            Bytes = bytes;
            unchecked
            {
                int h = (int)2166136261;
                for (int i = 0; i < bytes.Length; i++)
                    h = (h ^ bytes[i]) * 16777619;
                _hash = h;
            }
        }

        public bool Equals(ByteSequence? other)
        {
            if (other is null || Bytes.Length != other.Bytes.Length) return false;
            return Bytes.AsSpan().SequenceEqual(other.Bytes);
        }

        public override bool Equals(object? obj) => obj is ByteSequence other && Equals(other);
        public override int GetHashCode() => _hash;
    }

    public class CustomBPETokenizer
    {
        public int VocabSize { get; private set; }
        public Dictionary<string, int> SpecialTokens { get; private set; }
        public Dictionary<ByteSequence, int> InverseVocab { get; private set; } = new();
        public Dictionary<int, byte[]> IdToBytes { get; private set; } = new();
        public Dictionary<(int, int), int> Merges { get; private set; } = new();

        public CustomBPETokenizer(int vocabSize = 5000, bool initDefaultCodeTokens = true)
        {
            VocabSize = vocabSize;
            SpecialTokens = new Dictionary<string, int>
            {
                ["[PAD]"] = 0,
                ["[UNK]"] = 1,
                ["[BOS]"] = 2,
                ["[EOS]"] = 3,
                ["[INDENT_4]"] = 4,
                ["[INDENT_2]"] = 5,
                ["[TAB]"] = 6
            };

            int offset = SpecialTokens.Count;
            for (int i = 0; i < 256; i++)
            {
                RegisterToken(new[] { (byte)i }, i + offset);
            }

            foreach (var kv in SpecialTokens)
            {
                RegisterToken(Encoding.UTF8.GetBytes(kv.Key), kv.Value);
            }

            if (initDefaultCodeTokens)
            {
                var codeElements = new[] { "    ", "  ", "\t" };
                var keywords = new[]
                {
                    "public", "private", "protected", "class", "interface", "package", "import",
                    "return", "string", "int", "void", "boolean", "true", "false", "null",
                    "if", "else", "for", "while", "do", "break", "continue", "switch", "case",
                    "static", "final", "new", "this", "super", "try", "catch", "finally", "throw",
                    "val", "var", "fun", "object", "data", "init", "when", "is", "as",
                    "def", "end", "module", "nil", "elsif", "unless", "yield", "puts", "require",
                    "let", "rec", "match", "with", "type", "member", "open", "mutable"
                };
                AddPredefinedTokens(codeElements.Concat(keywords));
            }
        }

        private void RegisterToken(byte[] bytes, int id)
        {
            var seq = new ByteSequence(bytes);
            InverseVocab[seq] = id;
            IdToBytes[id] = bytes;
        }

        public void AddPredefinedTokens(IEnumerable<string> wordsList)
        {
            int currIdx = InverseVocab.Count;
            int added = 0;
            foreach (var word in wordsList)
            {
                byte[] wordBytes = Encoding.UTF8.GetBytes(word);
                var seq = new ByteSequence(wordBytes);
                if (!InverseVocab.ContainsKey(seq))
                {
                    RegisterToken(wordBytes, currIdx++);
                    added++;
                }
            }
            Console.WriteLine($"-> Добавлено {added} зарезервированных слов. Текущий размер словаря: {InverseVocab.Count}");
        }

        public static List<string> ExtractSeedWords(string datasetPath,int maxCount=300, int minFreq = 5)
        {
            string text = File.ReadAllText(datasetPath, Encoding.UTF8).ToLowerInvariant();
            return ExtractSeedWordsForText(text,maxCount, minFreq);
        }

        public static List<string> ExtractSeedWordsForText(string text, int maxCount = 300, int minFreq = 5)
        {
            var matches = Regex.Matches(text.ToLowerInvariant(), @"[a-zа-яё\-]+");
            var counts = new Dictionary<string, int>();
            foreach (Match m in matches)
            {
                counts.TryGetValue(m.Value, out int c);
                counts[m.Value] = c + 1;
            }

            var seedWords = counts
                .Where(kv => kv.Value >= minFreq)
                .OrderByDescending(kv => kv.Value)
                .Take(maxCount)
                .Select(kv => kv.Key)
                .ToList();

            Console.WriteLine($"--> Найдено {seedWords.Count} эталонных Ru/En слов с частотой >= {minFreq} (топ-{maxCount} по частоте)");
            return seedWords;
        }

        public void Train(IEnumerable<string> texts, Action<int>? onProgressPercent = null)
        {
            int offset = SpecialTokens.Count;
            var idsList = texts.Select(t => Encoding.UTF8.GetBytes(t).Select(b => b + offset).ToList()).ToList();

            int currIdx = InverseVocab.Count;
            int numMerges = VocabSize - currIdx;
            if (numMerges <= 0)
            {
                Console.WriteLine("Размер словаря уже заполнен!");
                return;
            }

            Console.WriteLine($"Начало обучения словаря BPE (C# Parallel). Целевой размер: {VocabSize}");

            for (int step = 0; step < numMerges; step++)
            {
                var stats = GetStatsParallel(idsList);
                if (stats.Count == 0) break;

                var bestPair = stats.Aggregate((l, r) => l.Value >= r.Value ? l : r).Key;
                Merges[bestPair] = currIdx;

                if (IdToBytes.TryGetValue(bestPair.Item1, out var b0) &&
                    IdToBytes.TryGetValue(bestPair.Item2, out var b1))
                {
                    byte[] mergedBytes = new byte[b0.Length + b1.Length];
                    Buffer.BlockCopy(b0, 0, mergedBytes, 0, b0.Length);
                    Buffer.BlockCopy(b1, 0, mergedBytes, b0.Length, b1.Length);
                    RegisterToken(mergedBytes, currIdx);
                }

                MergeInPlaceParallel(idsList, bestPair, currIdx);
                currIdx++;

                if (onProgressPercent != null && (step % Math.Max(1, numMerges / 100) == 0))
                    onProgressPercent((int)((step + 1) * 100L / numMerges));
            }

            Console.WriteLine($"Обучение завершено. Фактический размер словаря: {InverseVocab.Count}");
        }
        /// <summary>
        /// Обучает BPE-словарь напрямую по пути к текстовому файлу корпуса (например, bpe_corpus.txt).
        /// При необходимости ограничивает число считываемых строк параметром maxLines для быстрого обучения.
        /// </summary>
        public void TrainFromFile(string corpusFilePath, int maxLines = int.MaxValue, Action<int>? onProgressPercent = null)
        {
            if (!File.Exists(corpusFilePath))
                throw new FileNotFoundException($"Файл корпуса для обучения BPE не найден: {corpusFilePath}");

            Console.WriteLine($"Чтение корпуса для обучения BPE из файла: {corpusFilePath}");
            IEnumerable<string> ReadNonEmptyLines()
            {
                int count = 0;
                using var reader = new StreamReader(corpusFilePath, Encoding.UTF8);
                while (!reader.EndOfStream && count < maxLines)
                {
                    string? line = reader.ReadLine();
                    if (!string.IsNullOrWhiteSpace(line))
                    {
                        count++;
                        yield return line;
                    }
                }
            }

            Train(ReadNonEmptyLines(), onProgressPercent);
        }

        private static Dictionary<(int, int), int> GetStatsParallel(List<List<int>> idsList)
        {
            var globalStats = new ConcurrentDictionary<(int, int), int>();
            Parallel.ForEach(idsList, () => new Dictionary<(int, int), int>(), (ids, _, local) =>
            {
                for (int i = 0; i < ids.Count - 1; i++)
                {
                    var pair = (ids[i], ids[i + 1]);
                    local.TryGetValue(pair, out int c);
                    local[pair] = c + 1;
                }
                return local;
            },
            local =>
            {
                foreach (var kv in local)
                    globalStats.AddOrUpdate(kv.Key, kv.Value, (_, old) => old + kv.Value);
            });
            return new Dictionary<(int, int), int>(globalStats);
        }

        private static void MergeInPlaceParallel(List<List<int>> idsList, (int, int) pair, int newIdx)
        {
            Parallel.ForEach(idsList, ids =>
            {
                int write = 0, read = 0, count = ids.Count;
                while (read < count)
                {
                    if (read < count - 1 && ids[read] == pair.Item1 && ids[read + 1] == pair.Item2)
                    {
                        ids[write++] = newIdx;
                        read += 2;
                    }
                    else
                    {
                        ids[write++] = ids[read++];
                    }
                }
                if (write < count) ids.RemoveRange(write, count - write);
            });
        }

        public int[] EncodeNoPacket(string text)
        {
            if (string.IsNullOrEmpty(text)) return Array.Empty<int>();

            int offset = SpecialTokens.Count;
            byte[] raw = Encoding.UTF8.GetBytes(text);
            var ids = new List<int>(raw.Length);
            for (int i = 0; i < raw.Length; i++) ids.Add(raw[i] + offset);

            // Сначала склеиваем зарезервированные многобайтовые слова (если они не в Merges)
            foreach (var kv in InverseVocab.Where(x => x.Value >= offset + 256 && x.Key.Bytes.Length > 1 && !Merges.ContainsValue(x.Value))
                                             .OrderByDescending(x => x.Key.Bytes.Length))
            {
                byte[] pat = kv.Key.Bytes;
                int patLen = pat.Length;
                for (int i = 0; i <= ids.Count - patLen; i++)
                {
                    bool match = true;
                    for (int j = 0; j < patLen; j++)
                    {
                        if (ids[i + j] != pat[j] + offset) { match = false; break; }
                    }
                    if (match)
                    {
                        ids[i] = kv.Value;
                        ids.RemoveRange(i + 1, patLen - 1);
                    }
                }
            }

            // Применяем обученные BPE-слияния по порядку
            foreach (var kv in Merges)
            {
                if (ids.Count < 2) break;
                var pair = kv.Key;
                int mergeIdx = kv.Value;
                int write = 0, read = 0;
                while (read < ids.Count)
                {
                   
if (read < ids.Count - 1 && ids[read] == pair.Item1 && ids[read + 1] == pair.Item2)
                    {
                        ids[write++] = mergeIdx;
                        read += 2;
                    }
                    else
                    {
                        ids[write++] = ids[read++];
                    }
                }
                if (write < ids.Count) ids.RemoveRange(write, ids.Count - write);
            }
            return ids.ToArray();
        }
        public List<int[]> Encode(string text, int maxLength = 32, int stride = 24, bool addSpecialTokens = true)
        {
            int[] ids = EncodeNoPacket(text);
            int bosId = SpecialTokens["[BOS]"];
            int eosId = SpecialTokens["[EOS]"];
            int padId = SpecialTokens["[PAD]"];
            var allPackets = new List<int[]>();
            if (ids.Length == 0)
            {
                var empty = Enumerable.Repeat(padId, maxLength).ToArray();
                if (addSpecialTokens && maxLength >= 2) { empty[0] = bosId; empty[1] = eosId; }
                allPackets.Add(empty);
                return allPackets;
            }
            int startIdx = 0;
            int effectiveLen = addSpecialTokens ? maxLength - 2 : maxLength;
            while (startIdx < ids.Length || startIdx == 0)
            {
                int take = Math.Min(effectiveLen, Math.Max(0, ids.Length - startIdx));
                var packet = new int[maxLength];
                Array.Fill(packet, padId);
                int pos = 0;
                if (addSpecialTokens) packet[pos++] = bosId;
                Array.Copy(ids, startIdx, packet, pos, take);
                pos += take;
                if (addSpecialTokens) packet[pos] = eosId;
                allPackets.Add(packet);
                startIdx += stride;
                if (startIdx >= ids.Length) break;
            }
            return allPackets;
        }
        public string Decode(IEnumerable<int> ids)
        {
            var specialValues = new HashSet<int>(SpecialTokens.Values);
            using var ms = new MemoryStream();
            foreach (int id in ids)
            {
                if (specialValues.Contains(id)) continue;
                if (IdToBytes.TryGetValue(id, out var bytes))
                    ms.Write(bytes, 0, bytes.Length);
            }
            return Encoding.UTF8.GetString(ms.ToArray());
        }

        public void SaveToJson(string filepath)
        {
            var serializableVocab = new Dictionary<string, int>();
            var strictUtf8 = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false, throwOnInvalidBytes: true);
            foreach (var kv in InverseVocab)
            {
                try
                {
                    string key = strictUtf8.GetString(kv.Key.Bytes);
                    serializableVocab[key] = kv.Value;
                }
                catch (DecoderFallbackException)
                {
                    serializableVocab[$"__hex__{Convert.ToHexString(kv.Key.Bytes).ToLowerInvariant()}"] = kv.Value;
                }
            }
            var serializableMerges = Merges.ToDictionary(kv => $"{kv.Key.Item1},{kv.Key.Item2}", kv => kv.Value);
            var payload = new
            {
                vocab_size = VocabSize,
                special_tokens = SpecialTokens,
                vocab = serializableVocab,
                merges = serializableMerges
            };
            string json = JsonSerializer.Serialize(payload, new JsonSerializerOptions
            {
                WriteIndented = true,
                Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping
            });
            File.WriteAllText(filepath, json, Encoding.UTF8);
            Console.WriteLine($"Токенизатор успешно сохранен в файл: {filepath}");
        }
        public void LoadFromJson(string filepath)
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(filepath, Encoding.UTF8));
            var root = doc.RootElement;

            VocabSize = root.GetProperty("vocab_size").GetInt32();
            SpecialTokens = JsonSerializer.Deserialize<Dictionary<string, int>>(
                root.GetProperty("special_tokens").GetRawText())!;

            InverseVocab.Clear();
            IdToBytes.Clear();

            // 1. Загружаем все записи из раздела "vocab"
            foreach (var prop in root.GetProperty("vocab").EnumerateObject())
            {
                byte[] bytes = prop.Name.StartsWith("__hex__")
                    ? Convert.FromHexString(prop.Name.Substring("__hex__".Length))
                    : Encoding.UTF8.GetBytes(prop.Name);

                RegisterToken(bytes, prop.Value.GetInt32());
            }

            // 2. Загружаем все правила слияний "merges"
            Merges.Clear();
            foreach (var prop in root.GetProperty("merges").EnumerateObject())
            {
                var parts = prop.Name.Split(',');
                int id1 = int.Parse(parts[0]);
                int id2 = int.Parse(parts[1]);
                int newId = prop.Value.GetInt32();
                Merges[(id1, id2)] = newId;
            }

            // 3. ВОССТАНАВЛИВАЕМ все недостающие токены (включая кириллицу) из цепочки Merges!
            /*foreach (var kv in Merges.OrderBy(m => m.Value))
            {
                int id1 = kv.Key.Item1;
                int id2 = kv.Key.Item2;
                int newId = kv.Value;

                if (!IdToBytes.ContainsKey(newId) &&
                    IdToBytes.TryGetValue(id1, out var b1) &&
                    IdToBytes.TryGetValue(id2, out var b2))
                {
                    byte[] merged = new byte[b1.Length + b2.Length];
                    Buffer.BlockCopy(b1, 0, merged, 0, b1.Length);
                    Buffer.BlockCopy(b2, 0, merged, b1.Length, b2.Length);
                    RegisterToken(merged, newId);
                }
            }*/

            // 4. Также гарантируем наличие базовых 256 одиночных байт (offset .. offset + 255)
            int offset = SpecialTokens.Count;
            for (int b = 0; b < 256; b++)
            {
                int id = b + offset;
                if (!IdToBytes.ContainsKey(id))
                {
                    IdToBytes[id] = new[] { (byte)b };
                }
            }
#if false
            foreach(int tid in new int[] {772,773,1193,64086,34938,34949,374,46678,311 })
            {
                Console.WriteLine($"значение {tid} токена ={Decode(new int[] {tid})}");
            }
#endif
            Console.WriteLine($"Токенизатор успешно загружен! Уникальных строк: {InverseVocab.Count}, всего ID в декодере: {IdToBytes.Count}");
        }

    }
}