using System;
using System.IO;
using System.Text;
using System.Threading.Tasks;
using cstorchvk.io;

namespace MultimodalTrainer
{
    public sealed class BinaryDatasetReader : IDisposable
    {
        private readonly FileStream _fs;
        private readonly BinaryReader _br;
        private readonly long[] _offsets;
        private long _cursor;

        public long TotalRecords { get; }
        public int ImageSize { get; }
        public int PatchSize { get; }
        public int PatchElemsPerImg { get; }

        public BinaryDatasetReader(string binPath)
        {
            _fs = new FileStream(binPath, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 4 * 1024 * 1024);
            _br = new BinaryReader(_fs, Encoding.UTF8);

            string magic = Encoding.ASCII.GetString(_br.ReadBytes(8));
            if (magic != "VLM_BIN1")
                throw new InvalidDataException($"Неверный формат бинарного датасета: {magic}");

            TotalRecords = _br.ReadInt64();
            ImageSize = _br.ReadInt32();
            PatchSize = _br.ReadInt32();
            PatchElemsPerImg = _br.ReadInt32();
            _br.ReadInt32(); // Reserved

            _offsets = new long[TotalRecords];
            for (long i = 0; i < TotalRecords; i++)
                _offsets[i] = _br.ReadInt64();

            _cursor = 0;
        }

        /// <summary>
        /// Мгновенный переход к нужной записи (O(1) по таблице смещений для log_train.json).
        /// </summary>
        public void SeekToRecord(long recordIndex)
        {
            _cursor = Math.Clamp(recordIndex, 0, TotalRecords);
            if (_cursor < TotalRecords)
                _fs.Seek(_offsets[_cursor], SeekOrigin.Begin);
        }

        public PreparedGpuBatch? ReadNextBatch(int batchSize, int maxAnswerTokens, int numVisualTokens, int padId)
        {
            if (_cursor >= TotalRecords) return null;

            int curBatch = (int)Math.Min(batchSize, TotalRecords - _cursor);
            var prompts = new int[curBatch][];
            var answers = new int[curBatch][];
            var rawJpegBytes = new byte[curBatch][];

            // 1. Последовательно читаем бинарные поля из файла
            for (int b = 0; b < curBatch; b++)
            {
                _fs.Seek(_offsets[_cursor + b], SeekOrigin.Begin);

                int pLen = _br.ReadInt32();
                byte[] pBytes = _br.ReadBytes(pLen * sizeof(int));
                prompts[b] = new int[pLen];
                Buffer.BlockCopy(pBytes, 0, prompts[b], 0, pBytes.Length);

                int aLen = _br.ReadInt32();
                byte[] aBytes = _br.ReadBytes(aLen * sizeof(int));
                int cappedLen = Math.Min(aLen, maxAnswerTokens);
                answers[b] = new int[cappedLen];
                Buffer.BlockCopy(aBytes, 0, answers[b], 0, cappedLen * sizeof(int));

                // Читаем длину сжатого JPEG и сами байты картинки (вместо 602 КБ сырых патчей)
                int jpgLen = _br.ReadInt32();
                rawJpegBytes[b] = _br.ReadBytes(jpgLen);
            }
            _cursor += curBatch;

            // 2. Параллельно на CPU декодируем JPEG (уже нужного размера 448x448) в патчи
            float[] patchesBatch = new float[curBatch * PatchElemsPerImg];
            var textInList = new int[curBatch][];
            var targetsList = new int[curBatch][];
            int maxTextLen = 0;

            var parallelOpts = new ParallelOptions { MaxDegreeOfParallelism = 4 };
            Parallel.For(0, curBatch, parallelOpts, b =>
            {
                float[] singlePatches = ImagePatchExtractor.ExtractPatchesFromBytes(
                    rawJpegBytes[b], ImageSize, PatchSize);
                Array.Copy(singlePatches, 0, patchesBatch, b * PatchElemsPerImg, PatchElemsPerImg);

                int[] prompt = prompts[b];
                int[] answerIds = answers[b];

                int textInLen = prompt.Length + Math.Max(0, answerIds.Length - 1);
                int[] textIn = new int[textInLen];
                Array.Copy(prompt, 0, textIn, 0, prompt.Length);
                if (answerIds.Length > 1)
                    Array.Copy(answerIds, 0, textIn, prompt.Length, answerIds.Length - 1);

                int[] targets = new int[numVisualTokens + textInLen];
                Array.Fill(targets, padId);
                Array.Copy(answerIds, 0, targets, numVisualTokens + prompt.Length - 1, answerIds.Length);

                textInList[b] = textIn;
                targetsList[b] = targets;
            });

            // 3. Выравниваем батч по maxTextLen через padId
            for (int b = 0; b < curBatch; b++)
                if (textInList[b].Length > maxTextLen) maxTextLen = textInList[b].Length;

            int totalSeqLen = numVisualTokens + maxTextLen;
            int[] textInBatch = new int[curBatch * maxTextLen];
            int[] targetsBatch = new int[curBatch * totalSeqLen];
            Array.Fill(textInBatch, padId);
            Array.Fill(targetsBatch, padId);

            /* for (int b = 0; b < curBatch; b++)
             {
                 Array.Copy(textInList[b], 0, textInBatch, b * maxTextLen, textInList[b].Length);
                 Array.Copy(targetsList[b], 0, targetsBatch, b * totalSeqLen, targetsList[b].Length);
             }*/
            Parallel.For(0, curBatch, b =>
            {
                Array.Copy(textInList[b], 0, textInBatch, b * maxTextLen, textInList[b].Length);
                Array.Copy(targetsList[b], 0, targetsBatch, b * totalSeqLen, targetsList[b].Length);
            });

            return new PreparedGpuBatch(patchesBatch, textInBatch, targetsBatch, curBatch, maxTextLen);
        }

        public void Dispose()
        {
            _br.Dispose();
            _fs.Dispose();
        }
    }
}

