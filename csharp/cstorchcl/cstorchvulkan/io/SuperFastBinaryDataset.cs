using System;
using System.IO;
using System.IO.MemoryMappedFiles;

namespace cstorchvk.io
{
    public sealed class SuperFastBinaryDataset : IDisposable
    {
        private readonly MemoryMappedFile _mmf;
        private readonly MemoryMappedViewAccessor _accessor;
        private readonly long _totalTokens;
        private readonly long _streamLen;

        public int MaxLength { get; }
        public int BatchSize { get; }
        public int NumStepsPerEpoch { get; }

        public SuperFastBinaryDataset(string binPath, int maxLength, int batchSize)
        {
            MaxLength = maxLength;
            BatchSize = batchSize;

            long fileBytes = new FileInfo(binPath).Length;
            _totalTokens = fileBytes / sizeof(int);
            _streamLen = _totalTokens / batchSize;

            // Количество полных батчей (аналог DataLoader с drop_last=True)
            NumStepsPerEpoch = (int)((_streamLen - 1) / maxLength);

            _mmf = MemoryMappedFile.CreateFromFile(binPath, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
            _accessor = _mmf.CreateViewAccessor(0, fileBytes, MemoryMappedFileAccess.Read);
        }

        /// <summary>
        /// Извлекает батч X и Y формы [BatchSize * MaxLength] для шага stepIdx (без наложений).
        /// </summary>
        public (int[] batchX, int[] batchY) GetBatch(int stepIdx)
        {
            int totalElems = BatchSize * MaxLength;
            int[] batchX = new int[totalElems];
            int[] batchY = new int[totalElems];

            for (int b = 0; b < BatchSize; b++)
            {
                long streamStart = b * _streamLen;
                long startPos = streamStart + ((long)stepIdx * MaxLength);

                for (int t = 0; t < MaxLength; t++)
                {
                    long pos = startPos + t;
                    int xVal = (pos < _totalTokens) ? _accessor.ReadInt32(pos * sizeof(int)) : 0;
                    int yVal = (pos + 1 < _totalTokens) ? _accessor.ReadInt32((pos + 1) * sizeof(int)) : 0;

                    batchX[b * MaxLength + t] = xVal;
                    batchY[b * MaxLength + t] = yVal;
                }
            }

            return (batchX, batchY);
        }

        public void Dispose()
        {
            _accessor.Dispose();
            _mmf.Dispose();
        }
    }
}

