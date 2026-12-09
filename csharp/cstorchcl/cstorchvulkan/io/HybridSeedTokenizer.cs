using System;
using System.Collections;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Threading.Tasks;

namespace cstorchvk.io
{
    public class HybridSeedTokenizer
    {
        public int VocabSize { get; }
        public int MaxTokenBytes { get; }

        public Dictionary<string, int> SpecialTokens { get; } = new()
        {
            ["[PAD]"] = 0,
            ["[UNK]"] = 1,
            ["[BOS]"] = 2,
            ["[EOS]"] = 3
        };

        public List<byte[]> IdToBytes { get; private set; } = new();
        private readonly HashSet<string> _vocabKeys = new(StringComparer.Ordinal);
        private int _rawBytesStartId;
        private int _mergeableStartId;

        // Префиксное дерево (Trie) для мгновенного MaxMatch кодирования и поиска пересечений
        private sealed class TrieNode
        {
            public readonly Dictionary<byte, TrieNode> Next = new();
            public int TokenId = -1;
        }

        private TrieNode _encodeTrieRoot = new();

        public HybridSeedTokenizer(int vocabSize = 8192, int maxTokenBytes = 24)
        {
            VocabSize = vocabSize;
            MaxTokenBytes = maxTokenBytes;
            InitializeBaseVocab();
        }

        private void InitializeBaseVocab()
        {
            IdToBytes.Clear();
            _vocabKeys.Clear();

            // 0..3: Спецтокены
            foreach (var kv in SpecialTokens.OrderBy(x => x.Value))
            {
                IdToBytes.Add(Encoding.UTF8.GetBytes(kv.Key));
            }

            // 4..259: Базовые 256 байт (аварийный fallback, ИСКЛЮЧЕНЫ из цикла слияний!)
            _rawBytesStartId = IdToBytes.Count;
            for (int b = 0; b < 256; b++)
            {
                IdToBytes.Add(new[] { (byte)b });
            }

            // С ID = 260 начинается зона активных токенов, участвующих в слиянии:
            _mergeableStartId = IdToBytes.Count;

            // 1. Все базовые одиночные символы: перевод строки, табуляция, печатный ASCII (0x20..0x7E)
            AddUniqueToken(new[] { (byte)'\n' });
            AddUniqueToken(new[] { (byte)'\r' });
            AddUniqueToken(new[] { (byte)'\t' });
            for (int c = 32; c <= 126; c++)
            {
                AddUniqueToken(new[] { (byte)c });
            }

            // 2. Полный русский алфавит (заглавные и строчные + Ё/ё) в полноценной 2-байтовой UTF-8 кодировке
            const string cyrillicAlphabet = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдеёжзийклмнопрстуфхцчшщъыьэюя№«»—";
            foreach (char ch in cyrillicAlphabet)
            {
                AddUniqueToken(Encoding.UTF8.GetBytes(ch.ToString()));
            }

            RebuildEncodeTrie();
        }

        /// <summary>
        /// Добавляет пользовательские ключевые слова (например, static, def, Math, max, процессор и т.д.)
        /// в активную зону словаря перед запуском слияний.
        /// </summary>
        public void AddSeedWords(IEnumerable<string> words)
        {
            foreach (var w in words)
            {
                if (string.IsNullOrEmpty(w)) continue;
                byte[] bytes = Encoding.UTF8.GetBytes(w);
                if (bytes.Length <= MaxTokenBytes)
                {
                    AddUniqueToken(bytes);
                }
            }
            RebuildEncodeTrie();
        }

        private bool AddUniqueToken(byte[] bytes)
        {
            if (IdToBytes.Count >= VocabSize) return false;
            string hexKey = Convert.ToHexString(bytes);
            if (_vocabKeys.Add(hexKey))
            {
                IdToBytes.Add(bytes);
                return true;
            }
            return false;
        }

        /// <summary>
        /// Обучает гибридный словарь по файлу корпуса:
        /// на каждом раунде находит лучшие слияния среди активных токенов (без 256 сырых байт),
        /// отбирает top_k уникальных комбинаций и в конце сортирует словарь от длинных к коротким.
        /// </summary>
        public void TrainFromFile(string corpusFilePath, int? topKPerRound = null, Action<int>? onProgressPercent = null)
        {
            if (!File.Exists(corpusFilePath))
                throw new FileNotFoundException($"Не найден файл корпуса: {corpusFilePath}");

            byte[] corpusBytes = File.ReadAllBytes(corpusFilePath);
            int topK = topKPerRound ?? Math.Max(64, VocabSize / 10);
            int initialCount = IdToBytes.Count;
            int targetAdds = Math.Max(1, VocabSize - initialCount);

            Console.WriteLine($"Старт HybridSeedTokenizer: стартовых токенов={initialCount}, цель={VocabSize}, top_k/раунд={topK}");

            int round = 0;
            while (IdToBytes.Count < VocabSize)
            {
                round++;
                // Строим Trie только по активным (mergeable) токенам [260 .. Count)
                var activeTrie = BuildActiveMergeTrie();

                // Многопоточный подсчёт частот пересечений (TokenA + TokenB) в корпусе
                var pairCounts = CountAdjacentPairsParallel(corpusBytes, activeTrie);
                if (pairCounts.Count == 0) break;

                // Для каждого TokenA находим лучшего соседа TokenB с максимальной частотой
                var bestForEachToken = new Dictionary<int, (int TokenB, long Freq)>();
                foreach (var kv in pairCounts)
                {
                    int tokA = (int)(kv.Key >> 32);
                    int tokB = (int)(kv.Key & 0xFFFFFFFF);
                    long freq = kv.Value;

                    if (!bestForEachToken.TryGetValue(tokA, out var cur) || freq > cur.Freq)
                    {
                        bestForEachToken[tokA] = (tokB, freq);
                    }
                }

                // Сортируем кандидатов по частоте убывания и отбираем top_k уникальных склеек
                var candidates = bestForEachToken
                    .Select(kv => (TokA: kv.Key, TokB: kv.Value.TokenB, Freq: kv.Value.Freq))
                    .Where(x => x.Freq >= 2)
                    .OrderByDescending(x => x.Freq)
                    .ToList();

                int addedThisRound = 0;
                foreach (var cand in candidates)
                {
                    if (addedThisRound >= topK || IdToBytes.Count >= VocabSize)
                        break;

                    byte[] bytesA = IdToBytes[cand.TokA];
                    byte[] bytesB = IdToBytes[cand.TokB];
                    int totalLen = bytesA.Length + bytesB.Length;
                    if (totalLen > MaxTokenBytes) continue;

                    byte[] merged = new byte[totalLen];
                    Buffer.BlockCopy(bytesA, 0, merged, 0, bytesA.Length);
                    Buffer.BlockCopy(bytesB, 0, merged, bytesA.Length, bytesB.Length);

                    // Дедупликация: если "math."+"max" и "math"+".max" дали одинаковый массив байт,
                    // второй вариант автоматически отсеивается через _vocabKeys!
                    if (AddUniqueToken(merged))
                    {
                        addedThisRound++;
                    }
                }

                int pct = (int)Math.Min(100, (IdToBytes.Count - initialCount) * 100L / targetAdds);
                onProgressPercent?.Invoke(pct);

                if (addedThisRound == 0)
                    break;
            }

            // Шаг 4: Сортируем активную часть словаря [260 .. Count) по длине от длинных к коротким
            var mergeableSlice = IdToBytes.Skip(_mergeableStartId)
                .OrderByDescending(b => b.Length)
                .ThenBy(b => Convert.ToHexString(b), StringComparer.Ordinal)
                .ToList();

            IdToBytes.RemoveRange(_mergeableStartId, IdToBytes.Count - _mergeableStartId);
            IdToBytes.AddRange(mergeableSlice);

            RebuildEncodeTrie();
            Console.WriteLine($"\nОбучение HybridSeedTokenizer завершено за {round} раундов. Итоговый размер: {IdToBytes.Count}");
        }

        private TrieNode BuildActiveMergeTrie()
        {
            var root = new TrieNode();
            for (int id = _mergeableStartId; id < IdToBytes.Count; id++)
            {
                var node = root;
                byte[] bytes = IdToBytes[id];
                for (int i = 0; i < bytes.Length; i++)
                {
                    if (!node.Next.TryGetValue(bytes[i], out var next))
                    {
                        next = new TrieNode();
                        node.Next[bytes[i]] = next;
                    }
                    node = next;
                }
                node.TokenId = id;
            }
            return root;
        }

        private ConcurrentDictionary<long, long> CountAdjacentPairsParallel(byte[] corpus, TrieNode activeTrie)
        {
            var globalCounts = new ConcurrentDictionary<long, long>();
            int numChunks = Environment.ProcessorCount;
            int chunkSize = (corpus.Length + numChunks - 1) / numChunks;

            Parallel.For(0, numChunks, chunkIdx =>
            {
                int start = chunkIdx * chunkSize;
                int end = Math.Min(corpus.Length, start + chunkSize);
                if (start >= end) return;

                var localCounts = new Dictionary<long, long>(4096);
                var matchesA = new List<(int Id, int Len)>(8);

                for (int pos = start; pos < end; pos++)
                {
                    // Пропускаем байты продолжения UTF-8 (0x80..0xBF), чтобы начинать поиск только на границах символов
                    if ((corpus[pos] & 0xC0) == 0x80) continue;

                    matchesA.Clear();
                    var nodeA = activeTrie;
                    for (int i = pos; i < corpus.Length; i++)
                    {
                        //Используйте код с осторожностью.
if (!nodeA.Next.TryGetValue(corpus[i], out nodeA)) break;
                        if (nodeA.TokenId >= 0)
                            matchesA.Add((nodeA.TokenId, i - pos + 1));
                    }
                    if (matchesA.Count == 0) continue;
                    // Берём самое длинное совпадение A в позиции pos и смотрим все возможные продолжения B
                    var bestA = matchesA[^1];
                    int nextPos = pos + bestA.Len;
                    if (nextPos >= corpus.Length) continue;
                    var nodeB = activeTrie;
                    for (int j = nextPos; j < corpus.Length; j++)
                    {
                        if (!nodeB.Next.TryGetValue(corpus[j], out nodeB)) break;
                        if (nodeB.TokenId >= 0)
                        {
                            long pairKey = ((long)bestA.Id << 32) | (uint)nodeB.TokenId;
                            localCounts.TryGetValue(pairKey, out long c);
                            localCounts[pairKey] = c + 1;
                        }
                    }
                }
                foreach (var kv in localCounts)
                {
                    globalCounts.AddOrUpdate(kv.Key, kv.Value, (_, old) => old + kv.Value);
                }
            });
            return globalCounts;
        }
        private void RebuildEncodeTrie()
        {
            var root = new TrieNode();
            // Добавляем в Trie сначала активные токены (они уже отсортированы от длинных к коротким),
            // а затем 256 сырых байт на случай произвольных бинарных данных
            for (int id = _mergeableStartId; id < IdToBytes.Count; id++)
                InsertIntoTrie(root, IdToBytes[id], id);
            for (int id = _rawBytesStartId; id < _mergeableStartId; id++)
                InsertIntoTrie(root, IdToBytes[id], id);
            _encodeTrieRoot = root;
        }
        private static void InsertIntoTrie(TrieNode root, byte[] bytes, int id)
        {
            var node = root;
            for (int i = 0; i < bytes.Length; i++)
            {
                if (!node.Next.TryGetValue(bytes[i], out var next))
                {
                    next = new TrieNode();
                    node.Next[bytes[i]] = next;
                }
                node = next;
            }
            if (node.TokenId < 0)
                node.TokenId = id;
        }
        /// 
        /// Линейное кодирование текста (MaxMatch по Trie): гарантированно без потерь (0% [UNK]).
        /// 
        public int[] EncodeNoPacket(string text)
        {
            if (string.IsNullOrEmpty(text)) return Array.Empty<int>();
            byte[] bytes = Encoding.UTF8.GetBytes(text);
            var ids = new List<int>(bytes.Length / 2 + 1);
            int pos = 0;
            while (pos < bytes.Length)
            {
                var node = _encodeTrieRoot;
                int bestId = -1;
                int bestLen = 0;
                for (int i = pos; i < bytes.Length; i++)
                {
                    if (!node.Next.TryGetValue(bytes[i], out node)) break;
                    if (node.TokenId >= 0)
                    {
                        bestId = node.TokenId;
                        bestLen = i - pos + 1;
                    }
                }
                if (bestId >= 0)
                {
                    ids.Add(bestId);
                    pos += bestLen;
                }
                else
                {
                    // Fallback на сырой байт (ID = 4 + byte)
                    ids.Add(_rawBytesStartId + bytes[pos]);
                    pos++;
                }
            }
            return ids.ToArray();
        }
        /// 
        /// Декодирование последовательности ID обратно в строку UTF-8.
        /// 
        public string Decode(IEnumerable ids)
        {
            using var ms = new MemoryStream();
            foreach (int id in ids)
            {
                if (id >= _rawBytesStartId && id < IdToBytes.Count)
                {
                    byte[] b = IdToBytes[id];
                    ms.Write(b, 0, b.Length);
                }
            }
            return Encoding.UTF8.GetString(ms.ToArray());
        }
        public void SaveToJson(string filePath)
        {
            var hexList = IdToBytes.Select(b => Convert.ToHexString(b)).ToList();
            var dto = new
            {
                VocabSize,
                MaxTokenBytes,
                RawBytesStartId = _rawBytesStartId,
                MergeableStartId = _mergeableStartId,
                TokensHex = hexList
            };
            string json = JsonSerializer.Serialize(dto, new JsonSerializerOptions
            {
                WriteIndented = true,
                Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping
            });
            File.WriteAllText(filePath, json, Encoding.UTF8);
        }
        public void LoadFromJson(string filePath)
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(filePath, Encoding.UTF8));
            var root = doc.RootElement;
            _rawBytesStartId = root.GetProperty("RawBytesStartId").GetInt32();
            _mergeableStartId = root.GetProperty("MergeableStartId").GetInt32();
            IdToBytes.Clear();
            _vocabKeys.Clear();
            foreach (var item in root.GetProperty("TokensHex").EnumerateArray())
            {
                byte[] b = Convert.FromHexString(item.GetString()!);
                IdToBytes.Add(b);
                _vocabKeys.Add(Convert.ToHexString(b));
            }
            RebuildEncodeTrie();
        }
        /// <summary>
        /// Сохраняет словарь в читаемом виде:
        /// - Спецтокены (0..3) и активная зона (ID >= 260) сохраняются как обычный UTF-8 текст.
        /// - Базовые 256 сырых байт (4..259) сохраняются в hex-формате ("_hex00" .. "_hexFF").
        /// </summary>
        public void SaveReadableJson(string filePath)
        {
            var readableTokens = new Dictionary<int, string>(IdToBytes.Count);

            for (int id = 0; id < IdToBytes.Count; id++)
            {
                if (id >= _rawBytesStartId && id < _mergeableStartId)
                {
                    readableTokens[id] = $"_hex{Convert.ToHexString(IdToBytes[id])}";
                }
                else
                {
                    readableTokens[id] = Encoding.UTF8.GetString(IdToBytes[id]);
                }
            }

            var dto = new
            {
                VocabSize,
                MaxTokenBytes,
                RawBytesStartId = _rawBytesStartId,
                MergeableStartId = _mergeableStartId,
                TotalTokens = IdToBytes.Count,
                Tokens = readableTokens
            };

            string json = JsonSerializer.Serialize(dto, new JsonSerializerOptions
            {
                WriteIndented = true,
                Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping
            });

            File.WriteAllText(filePath, json, Encoding.UTF8);
        }

        /// <summary>
        /// Загружает словарь, сохранённый через SaveReadableJson.
        /// </summary>
        public void LoadFromReadableJson(string filePath)
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(filePath, Encoding.UTF8));
            var root = doc.RootElement;
            _rawBytesStartId = root.GetProperty("RawBytesStartId").GetInt32();
            _mergeableStartId = root.GetProperty("MergeableStartId").GetInt32();

            IdToBytes.Clear();
            _vocabKeys.Clear();

            foreach (var prop in root.GetProperty("Tokens").EnumerateObject())
            {
                string val = prop.Value.GetString()!;
                byte[] bytes = val.StartsWith("_hex", StringComparison.Ordinal) && val.Length == 6
                    ? Convert.FromHexString(val.Substring(4))
                    : Encoding.UTF8.GetBytes(val);

                IdToBytes.Add(bytes);
                _vocabKeys.Add(Convert.ToHexString(bytes));
            }

            RebuildEncodeTrie();
        }

    }
}
