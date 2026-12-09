using System;
using System.Collections.Generic;
using cstorchvk.compiler;
using cstorchvk.core;

namespace cstorchvk.nn
{
    public class PatchEmbedding : IDisposable
    {
        private readonly VirtualDevice _device;
        private readonly NnVkGlob _nn;
        private readonly string _layerId;

        public int NumPatches { get; }
        public int PatchDim { get; }
        public int DVision { get; }

        public Linear Proj { get; }
        public Tensor PosEmbed { get; } // [1, NumPatches, dVision]

        public PatchEmbedding(
            VirtualDevice device,
            NnVkGlob nn,
            int imageSize = 224,
            int patchSize = 16,
            int dVision = 384,
            string layerId = "vision.patch_embed")
        {
            if (dVision % device.DeviceCount != 0)
                throw new ArgumentException($"dVision ({dVision}) должен делиться на DeviceCount ({device.DeviceCount}).");

            _device = device;
            _nn = nn;
            _layerId = layerId;

            int grid = imageSize / patchSize;
            NumPatches = grid * grid;
            PatchDim = patchSize * patchSize * 3;
            DVision = dVision;

            Proj = new Linear(device, nn, PatchDim, dVision, $"{layerId}.proj");

            // Обучаемые позиционные эмбеддинги для каждого патча
            PosEmbed = new Tensor(new[] { 1, NumPatches, dVision }, device, $"{layerId}.pos_embed", requiresGrad: true);
            var rng = new Random(1337);
            float[] hostPos = new float[PosEmbed.Size];
            for (int i = 0; i < hostPos.Length; i++)
                hostPos[i] = (float)(rng.NextDouble() * 0.04 - 0.02);
            HostSender.ToDevice(hostPos, PosEmbed);
        }

        /// <summary>
        /// patchesHost: массив длины [Batch * NumPatches * PatchDim].
        /// Возвращает тензор [Batch, NumPatches, dVision].
        /// </summary>
        public Tensor Forward(float[] patchesHost, int batchSize)
        {
            var xPatches = new Tensor(
                patchesHost,
                new[] { batchSize, NumPatches, PatchDim },
                _device,
                $"{_layerId}.raw_input",
                requiresGrad: false);

            var projected = Proj.Forward(xPatches);

            // Прибавляем позиционные эмбеддинги ко всем элементам батча
            // (для Batch == 1 напрямую nn.Add; при Batch > 1 расширяем PosEmbed по батчу)
            if (batchSize == 1)
            {
                return _nn.Add(projected, PosEmbed, $"{_layerId}.add_pos");
            }
            else
            {
                // Для Batch > 1 используем Add с бродкастингом или повторяем PosEmbed
                return _nn.Add(projected, PosEmbed, $"{_layerId}.add_pos");
            }
        }

        public IEnumerable<Tensor> Parameters()
        {
            yield return Proj.Weight;
            yield return Proj.Bias;
            yield return PosEmbed;
        }

        public void Dispose()
        {
            Proj.Dispose();
            PosEmbed.Dispose();
        }
    }

    public class MultimodalProjector : IDisposable
    {
        private readonly NnVkGlob _nn;
        private readonly string _layerId;

        public Linear Fc1 { get; }
        public Linear Fc2 { get; }
        public Tensor OutNormGamma { get; }

        public MultimodalProjector(
            VirtualDevice device,
            NnVkGlob nn,
            int dVision,
            int dModelLlm,
            string layerId = "vision.projector")
        {
            _nn = nn;
            _layerId = layerId;

            Fc1 = new Linear(device, nn, dVision, dModelLlm, $"{layerId}.fc1");
            Fc2 = new Linear(device, nn, dModelLlm, dModelLlm, $"{layerId}.fc2");

            OutNormGamma = new Tensor(new[] { dModelLlm }, device, $"{layerId}.norm_gamma", requiresGrad: true);
            float[] ones = new float[dModelLlm];
            Array.Fill(ones, 1.0f);
            HostSender.ToDevice(ones, OutNormGamma);
        }

        /// <summary>
        /// Преобразует визуальные токены [Batch, NumPatches, dVision] -> [Batch, NumPatches, dModelLlm].
        /// </summary>
        public Tensor Forward(Tensor visionFeatures)
        {
            var h = _nn.SiLU(Fc1.Forward(visionFeatures), $"{_layerId}.silu");
            var proj = Fc2.Forward(h);
            return _nn.RmsNorm(proj, OutNormGamma, $"{_layerId}.norm");
        }

        public IEnumerable<Tensor> Parameters()
        {
            yield return Fc1.Weight; yield return Fc1.Bias;
            yield return Fc2.Weight; yield return Fc2.Bias;
            yield return OutNormGamma;
        }

        public void Dispose()
        {
            Fc1.Dispose();
            Fc2.Dispose();
            OutNormGamma.Dispose();
        }
    }
}
