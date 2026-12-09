using cstorchvk.io;
using System.Text;
using System.Text.Unicode;

namespace HybridSeedTokenizerTest
{
    internal class Program
    {
        static void Main(string[] args)
        {
            HybridSeedTokenizer hybridSeedTokenizer = new HybridSeedTokenizer(10000, 30);
            string keywords_dir = @"C:\LLModels\Gemma4_E2B\";
            List<string> kw = new List<string>();
            int TOTAL_COUNT = 500;
            Console.OutputEncoding = Encoding.Unicode;
            if (!File.Exists("hybr_tokenizer.json"))
            {
                foreach (string cd in new string[]
                {
                "code_keywords.json",
                "ru_keywords.json",
                "en_keywords.json"
                })
                {
                    string input_dir = keywords_dir + cd;
                    Console.WriteLine($"чтение ключевых слов из {input_dir}");
                    using (StreamReader reader = new StreamReader(input_dir))
                    {
                        for (int i = 0; i < TOTAL_COUNT; i++)
                        {
                            var s = reader.ReadLine();
                            if (reader.EndOfStream == false)
                            {
                                string line = reader.ReadLine();
                                //Console.WriteLine(line);
                                if (line == null || line.Contains(":") == false)
                                    break;
                                string nl = line.Split(":")[0];
                                while (nl.Contains('"'))
                                {
                                    nl = nl.Replace('"'.ToString(), "");
                                }
                                kw.Add(nl);
                            }
                            else
                            {
                                break;
                            }
                        }
                    }

                }
                hybridSeedTokenizer.AddSeedWords(kw);
                Console.WriteLine($"добавленно {kw.Count} уникальных ключевых слов");
                hybridSeedTokenizer.TrainFromFile(@"C:\LLModels\Gemma4_E2B\tokenizer_full_corpus.txt", onProgressPercent: pct => Console.Write($"\r   Прогресс HybridSeed: {pct}%"));
                hybridSeedTokenizer.SaveToJson("hybr_tokenizer.json");
            }
            else
            {
                Console.WriteLine("загрузка обученного словаря");
                hybridSeedTokenizer.LoadFromJson("hybr_tokenizer.json");
                hybridSeedTokenizer.SaveReadableJson("s_hybr_tokenizer.json");
                string tmp = "";
                foreach(char ch in "大象倒了")
                {
                    tmp += $"U+{Convert.ToUInt16(ch):X4} ";
                }
                string[] input = {
                    "кот ест рыбу",
                    "static void main(float[]args)",
                    tmp
                   // $"U+{Convert.ToInt16()}"
                   // "大象倒了"
                };
                foreach(var s in input)
                {
                    Console.WriteLine($"исходная строка:"+s);
                    var encode = hybridSeedTokenizer.EncodeNoPacket(s);
                    string decode = hybridSeedTokenizer.Decode(encode);
                    Console.WriteLine($"исходная строка и декодированная {(decode == s ? "" : " не")}совпадают,{(double)s.Length / (double)encode.Length} токена на символ");
                    Console.WriteLine("\n\n");
                }
            }
        }
    }
}
