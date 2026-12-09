using System;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;

namespace cstorchvk.io
{
    public static class ImagePatchExtractor
    {
        /// <summary>
        /// Кроссплатформенно загружает изображение (JPG/PNG/WebP/BMP), масштабирует до [imageSize x imageSize]
        /// с бикубической интерполяцией и нарезает на патчи [NumPatches, PatchDim].
        /// Значения пикселей нормализуются в [-1.0, 1.0] для сохранения точных цветовых оттенков.
        /// </summary>
        public static float[] ExtractPatchesFromFile(string imagePath, int imageSize = 224, int patchSize = 16)
        {
            if (imageSize % patchSize != 0)
                throw new ArgumentException($"imageSize ({imageSize}) должен делиться на patchSize ({patchSize}).");

            using Image<Rgb24> image = Image.Load<Rgb24>(imagePath);

            // Масштабируем до целевого разрешения (Bicubic сохраняет резкость границ и текста)
            if (image.Width != imageSize || image.Height != imageSize)
            {
                image.Mutate(ctx => ctx.Resize(new ResizeOptions
                {
                    Size = new Size(imageSize, imageSize),
                    Mode = ResizeMode.Stretch,
                    Sampler = KnownResamplers.Bicubic
                }));
            }

            int grid = imageSize / patchSize;
            int numPatches = grid * grid;
            int patchDim = patchSize * patchSize * 3;
            float[] patches = new float[numPatches * patchDim];

            // Безопасный и сверхбыстрый построчный доступ к пикселям без unsafe и LockBits
            image.ProcessPixelRows(accessor =>
            {
                for (int py = 0; py < grid; py++)
                {
                    for (int dy = 0; dy < patchSize; dy++)
                    {
                        int y = py * patchSize + dy;
                        Span<Rgb24> rowSpan = accessor.GetRowSpan(y);

                        for (int px = 0; px < grid; px++)
                        {
                            int patchIdx = py * grid + px;
                            int outOffset = patchIdx * patchDim + (dy * patchSize * 3);

                            for (int dx = 0; dx < patchSize; dx++)
                            {
                                Rgb24 pixel = rowSpan[px * patchSize + dx];
                                int localPix = dx * 3;

                                patches[outOffset + localPix + 0] = (pixel.R / 127.5f) - 1.0f;
                                patches[outOffset + localPix + 1] = (pixel.G / 127.5f) - 1.0f;
                                patches[outOffset + localPix + 2] = (pixel.B / 127.5f) - 1.0f;
                            }
                        }
                    }
                }
            });

            return patches;
        }
        public static float[] ExtractPatchesFromBytes(byte[] imageBytes, int imageSize = 224, int patchSize = 16)
        {
            using Image<Rgb24> image = Image.Load<Rgb24>(imageBytes);
            return ProcessImageToPatches(image, imageSize, patchSize);
        }

     

        private static float[] ProcessImageToPatches(Image<Rgb24> image, int imageSize, int patchSize)
        {
            if (imageSize % patchSize != 0)
                throw new ArgumentException($"imageSize ({imageSize}) должен делиться на patchSize ({patchSize}).");

            if (image.Width != imageSize || image.Height != imageSize)
            {
                image.Mutate(ctx => ctx.Resize(new ResizeOptions
                {
                    Size = new Size(imageSize, imageSize),
                    Mode = ResizeMode.Stretch,
                    Sampler = KnownResamplers.Bicubic
                }));
            }

            int grid = imageSize / patchSize;
            int numPatches = grid * grid;
            int patchDim = patchSize * patchSize * 3;
            float[] patches = new float[numPatches * patchDim];

            image.ProcessPixelRows(accessor =>
            {
                for (int py = 0; py < grid; py++)
                {
                    for (int dy = 0; dy < patchSize; dy++)
                    {
                        int y = py * patchSize + dy;
                        Span<Rgb24> rowSpan = accessor.GetRowSpan(y);

                        for (int px = 0; px < grid; px++)
                        {
                            int patchIdx = py * grid + px;
                            int outOffset = patchIdx * patchDim + (dy * patchSize * 3);

                            for (int dx = 0; dx < patchSize; dx++)
                            {
                                Rgb24 pixel = rowSpan[px * patchSize + dx];
                                int localPix = dx * 3;

                                patches[outOffset + localPix + 0] = (pixel.R / 127.5f) - 1.0f;
                                patches[outOffset + localPix + 1] = (pixel.G / 127.5f) - 1.0f;
                                patches[outOffset + localPix + 2] = (pixel.B / 127.5f) - 1.0f;
                            }
                        }
                    }
                }
            });

            return patches;
        }

    }
}

