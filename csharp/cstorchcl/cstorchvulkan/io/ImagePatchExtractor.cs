using System;
using System.IO;
using StbImageResizeSharp;
using StbImageSharp;

namespace cstorchvk.io
{
    public static class ImagePatchExtractor
    {
        /// <summary>
        /// Кроссплатформенно загружает изображение из файла (JPG/PNG/BMP/TGA),
        /// масштабирует до [imageSize x imageSize] и нарезает на патчи [NumPatches, PatchDim].
        /// Полностью свободная лицензия (Public Domain), без нативных зависимостей.
        /// </summary>
        public static float[] ExtractPatchesFromFile(string imagePath, int imageSize = 224, int patchSize = 16)
        {
            byte[] fileBytes = File.ReadAllBytes(imagePath);
            return ExtractPatchesFromBytes(fileBytes, imageSize, patchSize);
        }

        /// <summary>
        /// Декодирует изображение из массива байт, масштабирует до [imageSize x imageSize]
        /// и нарезает на патчи [NumPatches, PatchDim] с нормализацией в [-1.0, 1.0].
        /// </summary>
        public static unsafe float[] ExtractPatchesFromBytes(byte[] imageBytes, int imageSize = 224, int patchSize = 16)
        {
            if (imageSize % patchSize != 0)
                throw new ArgumentException($"imageSize ({imageSize}) должен делиться на patchSize ({patchSize}).");

            // Декодируем сразу в 3 канала RGB (ColorComponents.RedGreenBlue)
            ImageResult decoded = ImageResult.FromMemory(imageBytes, ColorComponents.RedGreenBlue);
            byte[] rgbPixels = decoded.Data;
            int srcWidth = decoded.Width;
            int srcHeight = decoded.Height;

            // Масштабируем до целевого разрешения, если размеры не совпадают
            if (srcWidth != imageSize || srcHeight != imageSize)
            {
                byte[] resizedPixels = new byte[imageSize * imageSize * 3];
                fixed (byte* pSrc = rgbPixels)
                fixed (byte* pDst = resizedPixels)
                {
                    StbImageResize.stbir_resize_uint8(
                        pSrc, srcWidth, srcHeight, 0,
                        pDst, imageSize, imageSize, 0,
                        3);
                }
                rgbPixels = resizedPixels;
            }

            int grid = imageSize / patchSize;
            int numPatches = grid * grid;
            int patchDim = patchSize * patchSize * 3;
            float[] patches = new float[numPatches * patchDim];

            // Нарезаем плоский массив RGB [imageSize, imageSize, 3] на патчи [NumPatches, PatchDim]
            for (int py = 0; py < grid; py++)
            {
                for (int dy = 0; dy < patchSize; dy++)
                {
                    int y = py * patchSize + dy;
                    int srcRowOffset = y * imageSize * 3;

                    for (int px = 0; px < grid; px++)
                    {
                        int patchIdx = py * grid + px;
                        int outOffset = patchIdx * patchDim + (dy * patchSize * 3);
                        int srcPixOffset = srcRowOffset + (px * patchSize * 3);

                        for (int dx = 0; dx < patchSize; dx++)
                        {
                            int sIdx = srcPixOffset + dx * 3;
                            int dIdx = outOffset + dx * 3;

                            patches[dIdx + 0] = (rgbPixels[sIdx + 0] / 127.5f) - 1.0f;
                            patches[dIdx + 1] = (rgbPixels[sIdx + 1] / 127.5f) - 1.0f;
                            patches[dIdx + 2] = (rgbPixels[sIdx + 2] / 127.5f) - 1.0f;
                        }
                    }
                }
            }

            return patches;
        }
    }
}


