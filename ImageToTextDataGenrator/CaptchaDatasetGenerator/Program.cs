using SixLabors.Fonts;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.Drawing;
using SixLabors.ImageSharp.Drawing.Processing;
using SixLabors.ImageSharp.Formats.Jpeg;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;
using SyntheticIdeAndSpecsGenerator;
using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text;
using System.Threading;
using System.Threading.Tasks;

namespace CaptchaDatasetGenerator
{
    internal static class Program
    {
        // Наборы символов (исключены визуально неотличимые O/0 при смешанном режиме, но оставлены в словах)
        private const string LatinChars = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
        private const string CyrillicChars = "АБВГДЕЖЗИКЛМНОПРСТУФХЦЧШЩЫЭЮЯабвгдежзиклмнопрстуфхцчшщыэюя";
        private const string Digits = "0123456789";

        private static readonly string[] EnglishWords =
        {
            "Radeon", "GeForce", "Ryzen", "Intel", "Core", "Memory", "Shader", "Vulkan",
            "Device", "Tensor", "Buffer", "Kernel", "Matrix", "Linear", "Vector", "Float",
            "Public", "Static", "Class", "Struct", "Return", "String", "System", "DirectX",
            "Socket", "Clock", "Boost", "Cache", "Thread", "Pixel", "Image", "Model"
        };

        private static readonly string[] RussianWords =
        {
            "Видеокарта", "Процессор", "Память", "Частота", "Ядро", "Шейдер", "Матрица",
            "Модель", "Словарь", "Данные", "Поток", "Буфер", "Экран", "Текст", "Картинка",
            "Слой", "Обучение", "Градиент", "Вектор", "Тензор", "Система", "Код", "Файл",
            "Ускоритель", "Разрядность", "Шина", "Питание", "Охлаждение", "Плата", "Чип"
        };

        static void Main(string[] args)
        {
            Program2.Main2(args);
            return;
            // Настройки генерации (можно переопределить через аргументы командной строки)
            string outputDir = args.Length > 0 ? args[0] : @"C:\LLModels\ImageToTextDatasets\captcha_10k";
            int totalSamples = args.Length > 1 && int.TryParse(args[1], out int n) ? n : 10000;
            int imgWidth = 448;
            int imgHeight = 160; // Удобное соотношение сторон для строковых капч

            Directory.CreateDirectory(outputDir);

            // Собираем системные шрифты, поддерживающие кириллицу и латиницу
            var fontFamilies = LoadSupportedFonts();
            if (fontFamilies.Count == 0)
            {
                Console.WriteLine("[ОШИБКА] Не найдены подходящие системные шрифты!");
                return;
            }

            Console.WriteLine($"Найдено шрифтов: {fontFamilies.Count} ({string.Join(", ", fontFamilies.Take(5).Select(f => f.Name))}...)");
            Console.WriteLine($"Старт генерации {totalSamples} пар (id.jpg + id.txt) в папку:\n  {outputDir}\n");

            var sw = Stopwatch.StartNew();
            int completed = 0;
            var jpegEncoder = new JpegEncoder { Quality = 90 };
            var parallelOptions = new ParallelOptions
            {
                MaxDegreeOfParallelism = 4 // Оставляем потоки свободными для системы и браузера
            };

            Parallel.For(0, totalSamples, parallelOptions, () => new Random(Guid.NewGuid().GetHashCode()), (id, state, rng) =>
            {
                string targetText = GenerateTargetText(rng);
                using var image = RenderCaptchaImage(targetText, imgWidth, imgHeight, fontFamilies, rng);

                string baseFileName = id.ToString("D6"); // 000000.jpg, 000001.jpg ...
                string jpgPath = System.IO.Path.Combine(outputDir, $"{baseFileName}.jpg");
                string txtPath = System.IO.Path.Combine(outputDir, $"{baseFileName}.txt");

                image.Save(jpgPath, jpegEncoder);
                File.WriteAllText(txtPath, targetText, Encoding.UTF8);

                int done = Interlocked.Increment(ref completed);
                if (done % 1000 == 0 || done == totalSamples)
                {
                    double speed = done / Math.Max(sw.Elapsed.TotalSeconds, 1e-6);
                    Console.Write($"\rСгенерировано: {done}/{totalSamples} ({speed:F0} пар/сек)   ");
                }

                return rng;
            }, _ => { });

            Console.WriteLine($"\n\nГотово! Создано {totalSamples} пар за {sw.Elapsed.TotalSeconds:F2} сек.");
        }

        private static string GenerateTargetText(Random rng)
        {
            int mode = rng.Next(100);

            if (mode < 35)
            {
                // Режим 1: Английские слова + числа
                string w1 = EnglishWords[rng.Next(EnglishWords.Length)];
                if (rng.Next(2) == 0) w1 = w1.ToUpperInvariant();
                int num = rng.Next(10, 9999);
                if (rng.Next(3) == 0)
                {
                    string w2 = EnglishWords[rng.Next(EnglishWords.Length)];
                    return $"{w1} {num} {w2}";
                }
                return $"{w1} {num}";
            }
            else if (mode < 70)
            {
                // Режим 2: Русские слова + числа
                string w1 = RussianWords[rng.Next(RussianWords.Length)];
                if (rng.Next(2) == 0) w1 = w1.ToUpperInvariant();
                int num = rng.Next(10, 9999);
                if (rng.Next(3) == 0)
                {
                    string w2 = RussianWords[rng.Next(RussianWords.Length)];
                    return $"{w1} {num} {w2}";
                }
                return $"{w1} {num}";
            }
            else
            {
                // Режим 3: Случайная капча из букв (RU/EN) и цифр длиной 5..16 символов
                int len = rng.Next(5, 17);
                var sb = new StringBuilder(len);
                int scriptType = rng.Next(3); // 0 = EN+Digits, 1 = RU+Digits, 2 = Смешанный RU+EN+Digits

                for (int i = 0; i < len; i++)
                {
                    if (i > 0 && i < len - 1 && len >= 10 && rng.Next(10) == 0)
                    {
                        sb.Append(' ');
                        continue;
                    }

                    int pick = rng.Next(10);
                    if (pick < 3)
                    {
                        sb.Append(Digits[rng.Next(Digits.Length)]);
                    }
                    else if (scriptType == 0 || (scriptType == 2 && pick < 6))
                    {
                        sb.Append(LatinChars[rng.Next(LatinChars.Length)]);
                    }
                    else
                    {
                        sb.Append(CyrillicChars[rng.Next(CyrillicChars.Length)]);
                    }
                }
                return sb.ToString().Trim();
            }
        }

        private static Image<Rgb24> RenderCaptchaImage(
            string text,
            int width,
            int height,
            List<FontFamily> families,
            Random rng)
        {
            bool darkTheme = rng.Next(3) == 0; // 33% тёмный фон, 67% светлый/цветной
            Rgb24 bgColor = darkTheme
                ? new Rgb24((byte)rng.Next(20, 55), (byte)rng.Next(20, 55), (byte)rng.Next(25, 65))
                : new Rgb24((byte)rng.Next(215, 250), (byte)rng.Next(215, 250), (byte)rng.Next(215, 250));

            var image = new Image<Rgb24>(width, height, bgColor);

            image.Mutate(ctx =>
            {
                // 1. Фоновые мягкие пятна / шумовые фигуры
                for (int i = 0; i < 12; i++)
                {
                   
                    Color blobColor = darkTheme
                        ? Color.FromRgb((byte)rng.Next(35, 85), (byte)rng.Next(35, 85), (byte)rng.Next(45, 95))
                        : Color.FromRgb((byte)rng.Next(180, 230), (byte)rng.Next(180, 230), (byte)rng.Next(180, 230));

                    var circle = new EllipsePolygon(
                        rng.Next(0, width),
                        rng.Next(0, height),
                        rng.Next(15, 55));
                    ctx.Fill(blobColor, circle);
                }

                // 2. Посимвольная отрисовка с индивидуальным наклоном, шрифтом и цветом
                float marginX = 22f;
                float usableWidth = width - marginX * 2f;
                float charStep = usableWidth / Math.Max(text.Length, 1);
                float baseFontSize = Math.Clamp(charStep * 1.25f, 22f, 54f);

                for (int i = 0; i < text.Length; i++)
                {
                    char ch = text[i];
                    if (ch == ' ') continue;

                    var family = families[rng.Next(families.Count)];
                    FontStyle style = rng.Next(3) == 0 ? FontStyle.Bold : FontStyle.Regular;
                    float fontSize = baseFontSize * (float)(0.85 + rng.NextDouble() * 0.3);
                    Font font = family.CreateFont(fontSize, style);

                    Color textColor = darkTheme
                        ? Color.FromRgb((byte)rng.Next(150, 255), (byte)rng.Next(150, 255), (byte)rng.Next(150, 255))
                        : Color.FromRgb((byte)rng.Next(10, 140), (byte)rng.Next(10, 140), (byte)rng.Next(10, 140));

                    float centerX = marginX + (i + 0.5f) * charStep + (float)(rng.NextDouble() * 6.0 - 3.0);
                    float centerY = height * 0.5f + (float)(rng.NextDouble() * 24.0 - 12.0);
                    float angleDeg = (float)(rng.NextDouble() * 44.0 - 22.0); // Поворот -22° .. +22°

                    var textOptions = new RichTextOptions(font)
                    {
                        Origin = new Vector2(centerX, centerY),
                        HorizontalAlignment = HorizontalAlignment.Center,
                        VerticalAlignment = VerticalAlignment.Center
                    };

                    // Применяем матрицу поворота вокруг центра символа
                   // Используйте код с осторожностью.
var rotMatrix = Matrix3x2.CreateRotation(angleDeg * MathF.PI / 180f, new Vector2(centerX, centerY));
                    ctx.SetDrawingTransform(rotMatrix);
                    ctx.DrawText(textOptions, ch.ToString(), textColor);
                }
                // Сбрасываем матрицу трансформации перед рисованием перечёркивающих линий
                ctx.SetDrawingTransform(Matrix3x2.Identity);
                // 3. Перечёркивающие линии-помехи (3..6 штук)
                int lineCount = rng.Next(3, 7);
                for (int l = 0; l < lineCount; l++)
                {
                    Color lineColor = darkTheme
                    ? Color.FromRgb((byte)rng.Next(120, 240), (byte)rng.Next(120, 240), (byte)rng.Next(120, 240))
                    : Color.FromRgb((byte)rng.Next(30, 160), (byte)rng.Next(30, 160), (byte)rng.Next(30, 160));
                    float thickness = (float)(1.2 + rng.NextDouble() * 1.8);
                    var p1 = new PointF(rng.Next(0, width / 3), rng.Next(10, height - 10));
                    var p2 = new PointF(rng.Next(width * 2 / 3, width), rng.Next(10, height - 10));
                    ctx.DrawLine(lineColor, thickness, p1, p2);
                }
            });
            // 4. Мелкозернистый цветовой шум по пикселям
            image.ProcessPixelRows(accessor =>
            {
                for (int y = 0; y < accessor.Height; y++)
                {
                    Span<Rgb24> row = accessor.GetRowSpan(y);
                    for (int x = 0; x < row.Length; x++)
                    {
                        if (rng.Next(12) == 0) // ~8% пикселей зашумлены
                        {
                            int delta = rng.Next(-35, 36);
                            row[x].R = (byte)Math.Clamp(row[x].R + delta, 0, 255);
                            row[x].G = (byte)Math.Clamp(row[x].G + delta, 0, 255);
                            row[x].B = (byte)Math.Clamp(row[x].B + delta, 0, 255);
                        }
                    }
                }
            });
            return image;
        }
        private static List<FontFamily> LoadSupportedFonts()
        {
            string[] preferred =
            {
"Arial", "Calibri", "Cambria", "Candara", "Comic Sans MS", "Consolas",
"Courier New", "Georgia", "Segoe UI", "Tahoma", "Times New Roman", "Trebuchet MS", "Verdana",
"DejaVu Sans", "Liberation Sans", "Ubuntu"
};
            var available = new List<FontFamily>();
            foreach (var name in preferred)
            {
                if (SystemFonts.TryGet(name, out var family))
                    available.Add(family);
            }
            if (available.Count == 0)
            {
                // Фильтруем системные шрифты по наличию глифов для латиницы и кириллицы
                foreach (var family in SystemFonts.Families)
                {
                    var font = family.CreateFont(12);
                    if (font.TryGetGlyphs(new SixLabors.Fonts.Unicode.CodePoint('A'), out _) &&
                    font.TryGetGlyphs(new SixLabors.Fonts.Unicode.CodePoint('Я'), out _))
                    {
                        available.Add(family);
                        if (available.Count >= 10) break;
                    }
                }
            }
            return available;
        }
    }
}
