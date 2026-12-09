using SixLabors.Fonts;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.Drawing.Processing;
using SixLabors.ImageSharp.Formats.Jpeg;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;
using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;

namespace SyntheticIdeAndSpecsGenerator
{
    internal static class Program2
    {
        private static readonly HashSet<string> Keywords = new(StringComparer.Ordinal)
        {
            "public", "private", "internal", "static", "readonly", "class", "struct", "void",
            "int", "uint", "float", "double", "bool", "string", "var", "new", "return", "if",
            "else", "for", "while", "using", "namespace", "unsafe", "fixed", "const", "half",
            "typedef", "groupshared", "in", "out", "ref", "#include", "#pragma", "#define", "#if", "#endif"
        };

        private static readonly HashSet<string> Types = new(StringComparer.Ordinal)
        {
            "Tensor", "VirtualDevice", "NnVkGlob", "VirtualBuffer", "MonarchLinear", "Random",
            "MathF", "Console", "StringBuilder", "StructuredBuffer", "RWStructuredBuffer",
            "float2", "float3", "float4", "uint3", "scalar_t", "PushConsts", "Exception", "File"
        };

        private static readonly string[] BuiltinCodeSnippets =
        {
            @"public class LinearMemoryBlock : IDisposable
{
    private readonly VirtualDevice _device;
    private readonly NnVkGlob _nn;
    public Tensor NormGamma { get; }

    public Tensor Forward(Tensor x, int seqLen)
    {
        var normed = _nn.RmsNorm(x, NormGamma, ""norm1"");
        float scale = 1.0f / MathF.Sqrt(256.0f);
        return _nn.Add(x, normed, ""residual"");
    }
}",
            @"#include <DirectXMath.h>
using namespace DirectX;

struct float4
{
    float x, y, z, w;
    float4(float ax = 0.0f, float ay = 0.0f) : x(ax), y(ay), z(0.0f), w(1.0f) {}
};

// Compute kernel dispatch
void main(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= 1024) return;
    float acc = 0.5f * float(tid.x);
}",
            @"public static float[] NormalizeBuffer(float[] input, float eps = 1e-5f)
{
    float sumSq = 0.0f;
    for (int i = 0; i < input.Length; i++)
    {
        sumSq += input[i] * input[i];
    }
    float invRms = 1.0f / MathF.Sqrt(sumSq / input.Length + eps);
    float[] output = new float[input.Length];
    for (int i = 0; i < input.Length; i++)
        output[i] = input[i] * invRms;
    return output;
}",
            @"[shader(""compute"")]
[numthreads(256, 1, 1)]
void monarch_forward(uint3 tid : SV_DispatchThreadID)
{
    uint total = pc.NumTokens * pc.OutFeatures;
    if (tid.x >= total) return;
    uint outIdx = tid.x % pc.OutFeatures;
    float accOut = (pc.HasBias == 1) ? float(Bias[outIdx]) : 0.0f;
    Y[tid.x] = scalar_t(accOut);
}"
        };

     public   static void Main2(string[] args)
        {
            string outputDir = args.Length > 0 ? args[0] : @"C:\LLModels\ImageToTextDatasets\synthetic_data";
            int totalSamples = args.Length > 1 && int.TryParse(args[1], out int n) ? n : 6000;
            // Необязательный путь к реальным исходникам .cs / .slang для извлечения живых кусков кода
            string? sourceCodeDir = args.Length > 2 ? args[2] : null;

            Directory.CreateDirectory(outputDir);

            var monoFamily = LoadMonoFont();
            var uiFamily = LoadUiFont();
            var codePool = BuildCodePool(sourceCodeDir);

            Console.WriteLine($"Моноширинный шрифт: {monoFamily.Name} | UI-шрифт: {uiFamily.Name}");
            Console.WriteLine($"Загружено шаблонов/фрагментов кода: {codePool.Count}");
            Console.WriteLine($"Генерация {totalSamples} пар (.jpg + .txt + .otxt) в {outputDir} (лимит 6 потоков)...\n");

            var parallelOpts = new ParallelOptions { MaxDegreeOfParallelism = 6 };
            var jpegEncoder = new JpegEncoder { Quality = 92 };
            var sw = Stopwatch.StartNew();
            int completed = 0;

            Parallel.For(0, totalSamples, parallelOpts, () => new Random(Guid.NewGuid().GetHashCode()), (id, state, rng) =>
            {
                string baseName = id.ToString("D6");
                string jpgPath = Path.Combine(outputDir, $"{baseName}.jpg");
                string txtPath = Path.Combine(outputDir, $"{baseName}.txt");
                string otxtPath = Path.Combine(outputDir, $"{baseName}.otxt");

                Image<Rgb24> image;
                string ocrText;
                string captionText;

                if (id % 2 == 0)
                {
                    // 50%: Скриншот кода IDE с цветной подсветкой синтаксиса
                    (image, ocrText, captionText) = GenerateIdeCodeSample(codePool, monoFamily, rng);
                }
                else
                {
                    // 50%: Карточка технических характеристик (RU / EN)
                    (image, ocrText, captionText) = GenerateHardwareSpecSample(uiFamily, rng);
                }

                using (image)
                {
                    image.Save(jpgPath, jpegEncoder);
                }
                File.WriteAllText(txtPath, ocrText, Encoding.UTF8);
                File.WriteAllText(otxtPath, captionText, Encoding.UTF8);

                int done = Interlocked.Increment(ref completed);
                if (done % 500 == 0 || done == totalSamples)
                {
                    double speed = done / Math.Max(sw.Elapsed.TotalSeconds, 1e-6);
                    Console.Write($"\rСгенерировано: {done}/{totalSamples} ({speed:F1} пар/сек)   ");
                }

                return rng;
            }, _ => { });

            Console.WriteLine($"\n\nГотово! Создано {totalSamples} примеров за {sw.Elapsed.TotalSeconds:F2} сек.");
        }

        // =========================================================================
        // 1. ГЕНЕРАТОР СКРИНШОТОВ КОДА IDE (C# / C++ / Slang)
        // =========================================================================
        private static (Image<Rgb24> Image, string OcrText, string CaptionText) GenerateIdeCodeSample(
            List<string> codePool, FontFamily monoFamily, Random rng)
        {
            int width = 512;
            int height = 512;
            bool darkTheme = rng.Next(4) != 0; // 75% тёмная тема VS/Rider, 25% светлая

            Rgb24 bgColor = darkTheme ? new Rgb24(30, 30, 30) : new Rgb24(248, 248, 248);
            Rgb24 gutterBg = darkTheme ? new Rgb24(37, 37, 38) : new Rgb24(235, 235, 235);
            Color lineNumColor = darkTheme ? Color.FromRgb(110, 118, 129) : Color.FromRgb(120, 120, 120);

            string snippet = codePool[rng.Next(codePool.Count)];
            var rawLines = snippet.Replace("\r\n", "\n").Split('\n')
                .Take(16) // До 16 строк на кадр для крупного читаемого шрифта
                .Select(l => l.Length > 54 ? l.Substring(0, 54) : l)
                .ToArray();

            int startLineNum = rng.Next(1, 250);
            float fontSize = rng.Next(15, 19);
            Font font = monoFamily.CreateFont(fontSize, FontStyle.Regular);
            float lineHeight = fontSize * 1.45f;
            float charWidth = fontSize * 0.60f;

            var image = new Image<Rgb24>(width, height, bgColor);
            image.Mutate(ctx =>
            {
                // Полоса номеров строк слева
                ctx.Fill(gutterBg, new RectangleF(0, 0, 52, height));

                for (int row = 0; row < rawLines.Length; row++)
                {
                    float y = 16 + row * lineHeight;
                    string lineNumStr = (startLineNum + row).ToString().PadLeft(3);
                    ctx.DrawText(lineNumStr, font, lineNumColor, new PointF(10, y));

                    string line = rawLines[row];
                    if (string.IsNullOrEmpty(line)) continue;

                    // Разбиваем строку на токены для подсветки синтаксиса
                    var tokens = Regex.Matches(line, @"(\s+|//.*$|\""[^\""]*\""|\b\d+(\.\d+)?f?\b|\b[A-Za-z_#][A-Za-z0-9_]*\b|.)");
                    float cursorX = 62f;

                    foreach (Match m in tokens)
                    {
                        string tok = m.Value;
                        Color tokColor = GetSyntaxColor(tok, darkTheme);
                        ctx.DrawText(tok, font, tokColor, new PointF(cursorX, y));
                        cursorX += tok.Length * charWidth;
                    }
                }
            });

            string cleanCode = string.Join("\n", rawLines).Trim();
            bool ruDesc = rng.Next(2) == 0;
            string caption = ruDesc
                ? $"Скриншот редактора кода ({(darkTheme ? "тёмная" : "светлая")} тема) с подсветкой синтаксиса, содержащий {rawLines.Length} строк исходного кода программы."
                : $"A {(darkTheme ? "dark" : "light")} theme IDE code editor screenshot with syntax highlighting showing {rawLines.Length} lines of source code.";

            return (image, cleanCode, caption);
        }

        private static Color GetSyntaxColor(string token, bool dark)
        {
            if (token.StartsWith("//"))
                return dark ? Color.FromRgb(106, 153, 85) : Color.FromRgb(0, 128, 0);
            if (token.StartsWith("\""))
                return dark ? Color.FromRgb(206, 145, 120) : Color.FromRgb(163, 21, 21);
            if (char.IsDigit(token[0]))
                return dark ? Color.FromRgb(181, 206, 168) : Color.FromRgb(9, 134, 88);
            if (Keywords.Contains(token))
                return dark ? Color.FromRgb(86, 156, 214) : Color.FromRgb(0, 0, 255);
            if (Types.Contains(token))
                return dark ? Color.FromRgb(78, 201, 176) : Color.FromRgb(43, 145, 175);

           // Используйте код с осторожностью.
return dark ? Color.FromRgb(220, 220, 220) : Color.FromRgb(30, 30, 30);
        }
        // =========================================================================
        // 2. ГЕНЕРАТОР КАРТОЧЕК ХАРАКТЕРИСТИК ЖЕЛЕЗА (RU + EN)
        // =========================================================================
        private static (Image<Rgb24> Image, string OcrText, string CaptionText) GenerateHardwareSpecSample(
        FontFamily uiFamily, Random rng)
        {
            int width = 512;
            int height = 512;
            bool isRussian = rng.Next(2) == 0;
            string[] vendors = { "AMD", "NVIDIA", "Intel" };
            string vendor = vendors[rng.Next(vendors.Length)];
            string modelName = vendor switch
            {
                "AMD" => new[] { "Radeon RX 7900 XTX", "Radeon HD 6970", "Ryzen 7 7800X3D", "Ryzen 5 5500X3D", "Instinct MI250X" }[rng.Next(5)],
                "NVIDIA" => new[] { "GeForce RTX 4080", "GeForce GTX 980 Ti", "GeForce RTX 2060", "Tesla V100", "Quadro K5000" }[rng.Next(5)],
                _ => new[] { "Core i7-1165G7", "Core Ultra 7 270K", "Arc A770 16GB", "Xeon Platinum 8480" }[rng.Next(4)]
            };
            string title = $"{vendor} {modelName}";
            string arch = new[] { "RDNA 3", "Ada Lovelace", "Zen 4", "Turing", "Willow Cove", "Cayman", "Maxwell" }[rng.Next(7)];
            int cores = new[] { 6, 8, 16, 800, 1536, 1920, 2816, 4352, 6144 }[rng.Next(9)];
            int clockMhz = rng.Next(900, 4800);
            int memGb = new[] { 2, 4, 6, 8, 12, 16, 24, 32 }[rng.Next(8)];
            string memType = new[] { "GDDR5", "GDDR6", "GDDR6X", "HBM2", "DDR5" }[rng.Next(5)];
            int busBit = new[] { 64, 128, 192, 256, 384, 512, 4096 }[rng.Next(7)];
            int tdpW = rng.Next(28, 355);
            int priceUsd = rng.Next(129, 1499);
            Color accentColor = vendor switch
            {
                "AMD" => Color.FromRgb(210, 45, 45),
                "NVIDIA" => Color.FromRgb(105, 175, 25),
                _ => Color.FromRgb(25, 115, 210)
            };
            var rows = isRussian
            ? new[]
            {
("Архитектура", arch),
("Ядра / Блоки", cores.ToString()),
("Частота", $"{clockMhz} МГц"),
("Объем памяти", $"{memGb} ГБ"),
("Тип памяти", memType),
("Шина памяти", $"{busBit} бит"),
("Теплопакет (TDP)", $"{tdpW} Вт"),
("Цена на старте", $"${priceUsd}")
            }
            : new[]
            {
("Architecture", arch),
("Cores / Units", cores.ToString()),
("Boost Clock", $"{clockMhz} MHz"),
("Memory Size", $"{memGb} GB"),
("Memory Type", memType),
("Bus Width", $"{busBit} bit"),
("TDP", $"{tdpW} W"),
("Launch Price", $"${priceUsd}")
            };
            var bg_colr = new Rgb24(250, 250, 252);
            var image = new Image<Rgb24>(width, height,bg_colr );
            Font titleFont = uiFamily.CreateFont(24, FontStyle.Bold);
            Font badgeFont = uiFamily.CreateFont(14, FontStyle.Bold);
            Font rowFont = uiFamily.CreateFont(16, FontStyle.Regular);
            Font rowBoldFont = uiFamily.CreateFont(16, FontStyle.Bold);
            image.Mutate(ctx =>
            {
                // Верхняя акцентная полоса и заголовок
                ctx.Fill(accentColor, new RectangleF(0, 0, width, 10));
                ctx.DrawText(title, titleFont, Color.FromRgb(25, 25, 30), new PointF(24, 24));
                // 3 верхние плашки характеристик
                string[] badges = { arch, $"{memGb} {(isRussian ? "ГБ" : "GB")} {memType}", $"{busBit} {(isRussian ? "бит" : "bit")}" };
                for (int b = 0; b < 3; b++)
                {
                    float bx = 24 + b * 156;
                    ctx.Fill(Color.FromRgb(235, 238, 242), new RectangleF(bx, 66, 146, 36));
                    ctx.DrawText(badges[b], badgeFont, Color.FromRgb(40, 45, 55), new PointF(bx + 12, 75));
                }
                // Таблица характеристик
                for (int r = 0; r < rows.Length; r++)
                {
                    float ry = 122 + r * 44;
                    if (r % 2 == 0)
                        ctx.Fill(Color.FromRgb(242, 244, 248), new RectangleF(24, ry - 4, width - 48, 36));
                    ctx.DrawText(rows[r].Item1, rowFont, Color.FromRgb(90, 95, 105), new PointF(34, ry + 4));
                    ctx.DrawText(rows[r].Item2, rowBoldFont, Color.FromRgb(20, 20, 25), new PointF(280, ry + 4));
                }
            });
            var sbOcr = new StringBuilder();
            sbOcr.AppendLine(title);
            foreach (var r in rows)
                sbOcr.AppendLine($"{r.Item1}: {r.Item2}");
            string caption = isRussian
            ? $"Карточка технических характеристик {title} на архитектуре {arch} с памятью {memGb} ГБ {memType}, шиной {busBit} бит, частотой {clockMhz} МГц и TDP {tdpW} Вт."
            : $"Technical specification card for {title} based on {arch} architecture featuring {memGb} GB {memType} memory, {busBit}-bit bus, {clockMhz} MHz clock, and {tdpW} W TDP.";
            return (image, sbOcr.ToString().Trim(), caption);
        }
        private static List<string> BuildCodePool(string? sourceCodeDir)
        {
            var pool = new List<string>(BuiltinCodeSnippets);
            if (!string.IsNullOrWhiteSpace(sourceCodeDir) && Directory.Exists(sourceCodeDir))
            {
                var files = Directory.GetFiles(sourceCodeDir, ".", SearchOption.AllDirectories)
                .Where(f => f.EndsWith(".cs", StringComparison.OrdinalIgnoreCase)
                || f.EndsWith(".slang", StringComparison.OrdinalIgnoreCase));
                foreach (var file in files)
                {
                    var lines = File.ReadAllLines(file, Encoding.UTF8)
                    .Where(l => !string.IsNullOrWhiteSpace(l))
                    .ToArray();
                    for (int i = 0; i + 12 < lines.Length; i += 10)
                    {
                        pool.Add(string.Join("\n", lines.Skip(i).Take(14)));
                    }
                }
            }
            return pool;
        }
        private static FontFamily LoadMonoFont()
        {
            string[] candidates = { "Consolas", "Courier New", "Lucida Console", "DejaVu Sans Mono", "Liberation Mono" };
            foreach (var name in candidates)
                if (SystemFonts.TryGet(name, out var f)) return f;
            return SystemFonts.Families.First();
        }
        private static FontFamily LoadUiFont()
        {
            string[] candidates = { "Segoe UI", "Arial", "Calibri", "Tahoma", "Verdana", "DejaVu Sans" };
            foreach (var name in candidates)
                if (SystemFonts.TryGet(name, out var f)) return f;
            return SystemFonts.Families.First();
        }
    }
}