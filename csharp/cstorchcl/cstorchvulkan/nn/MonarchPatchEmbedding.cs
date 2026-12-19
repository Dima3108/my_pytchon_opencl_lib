using System;
using System.Collections.Generic;
using cstorchvk.compiler;
using cstorchvk.core;

namespace cstorchvk.nn
{
    public class MonarchPatchEmbedding : IDisposable
    {
        private readonly VirtualDevice _device;
        private readonly NnVkGlob _nn;
        private readonly string _layerId;

        public int NumPatches { get; }
        public int PatchDim { get; }
        public MonarchLinear Proj { get; }
        public Tensor PosEmbed { get; }
        private int DVision;
        public MonarchPatchEmbedding(
            VirtualDevice device, NnVkGlob nn,
            int imageSize = 224, int patchSize = 16, int dVision = 384,
            string layerId = "vlm.patch_embed")
        {
            _device = device;
            _nn = nn;
            _layerId = layerId;

            int grid = imageSize / patchSize;
            NumPatches = grid * grid;
            PatchDim = patchSize * patchSize * 3; // 768 (24 x 32) -> 384 (16 x 24)

            Proj = new MonarchLinear(device, nn, PatchDim, dVision, hasBias: true, $"{layerId}.proj");
            DVision = dVision;
            PosEmbed = new Tensor(new[] { 1, NumPatches, dVision }, device, $"{layerId}.pos_embed", requiresGrad: true);
            var rng = new Random(1337);
            float[] hostPos = new float[PosEmbed.Size];
            for (int i = 0; i < hostPos.Length; i++)
                hostPos[i] = (float)(rng.NextDouble() * 0.04 - 0.02);
            HostSender.ToDevice(hostPos, PosEmbed);
        }

        public Tensor Forward(float[] patchesHost, int batchSize)
        {
            var xPatches = new Tensor(
                patchesHost, new[] { batchSize, NumPatches, PatchDim }, _device, $"{_layerId}.raw_input", requiresGrad: false);
            var projected = Proj.Forward(xPatches);

            if (batchSize == 1)
                return _nn.Add(projected, PosEmbed, $"{_layerId}.add_pos");

            // Размножаем PosEmbed [1, NumPatches, dVision] -> [batchSize, NumPatches, dVision] через CopyBufferSlice
            var posBatch = new Tensor(new[] { batchSize, NumPatches, DVision }, _device, $"{_layerId}.pos_batch", requiresGrad: PosEmbed.RequiresGrad);
            int elemBytes = _device.DefaultDataType == DataType.Float16 ? sizeof(ushort) : sizeof(float);
            long sliceBytes = (long)NumPatches * DVision * elemBytes;
            for (int b = 0; b < batchSize; b++)
                _device.CopyBufferSlice(PosEmbed.DataBuffer, 0, posBatch.DataBuffer, b * sliceBytes, sliceBytes, 0);

            if (PosEmbed.RequiresGrad)
                posBatch.Creator = new RepeatBatchOp(PosEmbed, posBatch, batchSize, _nn, _layerId);

            return _nn.Add(projected, posBatch, $"{_layerId}.add_pos");
        }


        public IEnumerable<Tensor> Parameters()
        {
            foreach (var p in Proj.Parameters()) yield return p;
            yield return PosEmbed;
        }

        public void Dispose()
        {
            Proj.Dispose();
            PosEmbed.Dispose();
        }
    }

    public class MonarchMultimodalProjector : IDisposable
    {
        private readonly NnVkGlob _nn;
        private readonly int _gridSize;
        private readonly string _layerId;

        public MonarchLinear Fc1 { get; }
        public MonarchLinear Fc2 { get; }
        public Tensor OutNormGamma { get; }

        public MonarchMultimodalProjector(
            VirtualDevice device, NnVkGlob nn,
            int dVision, int dModelLlm, int gridSize,
            string layerId = "vlm.projector")
        {
            if (gridSize % 2 != 0)
                throw new ArgumentException($"gridSize ({gridSize}) должен быть чётным для Pixel Unshuffle 2x2.");

            _nn = nn;
            _gridSize = gridSize;
            _layerId = layerId;

            // После PixelUnshuffle 2x2 число каналов увеличивается в 4 раза (dVision * 4)
            Fc1 = new MonarchLinear(device, nn, dVision * 4, dModelLlm, hasBias: true, $"{layerId}.fc1");
            Fc2 = new MonarchLinear(device, nn, dModelLlm, dModelLlm, hasBias: true, $"{layerId}.fc2");

            OutNormGamma = new Tensor(new[] { dModelLlm }, device, $"{layerId}.norm_gamma", requiresGrad: true);
            float[] ones = new float[dModelLlm];
            Array.Fill(ones, 1.0f);
            HostSender.ToDevice(ones, OutNormGamma);
        }

        public Tensor Forward(Tensor visionFeatures)
        {
            // [Batch, grid*grid, dVision] -> [Batch, (grid/2)*(grid/2), dVision * 4]
            var unshuffled = _nn.PixelUnshuffle2x2(visionFeatures, _gridSize, _gridSize, $"{_layerId}.unshuffle");
            var h = _nn.SiLU(Fc1.Forward(unshuffled), $"{_layerId}.silu");
            return _nn.RmsNorm(Fc2.Forward(h), OutNormGamma, $"{_layerId}.norm");
        }

        public IEnumerable<Tensor> Parameters()
        {
            foreach (var p in Fc1.Parameters()) yield return p;
            foreach (var p in Fc2.Parameters()) yield return p;
            yield return OutNormGamma;
        }

        public void Dispose()
        {
            Fc1.Dispose();
            Fc2.Dispose();
            OutNormGamma.Dispose();
        }
    }

    public class MonarchVisionEncoderBlock : IDisposable
    {
        private readonly NnVkGlob _nn;
        private readonly string _layerId;

        public Tensor Norm1Gamma { get; }
        public MonarchBellAttention Attn { get; }
        public Tensor Norm2Gamma { get; }
        public MonarchSwiGLUFFN Ffn { get; }

        public MonarchVisionEncoderBlock(VirtualDevice device, NnVkGlob nn, int dVision, int numHeads = 6, string layerId = "vit")
        {
            _nn = nn;
            _layerId = layerId;

            Norm1Gamma = CreateOnes(device, dVision, $"{layerId}.norm1");
            Attn = new MonarchBellAttention(
                device, nn, dVision, numQHeads: numHeads, numKvHeads: numHeads,
                isCausal: false, useRope: false, layerId: $"{layerId}.attn");

            Norm2Gamma = CreateOnes(device, dVision, $"{layerId}.norm2");
            int dFf = (int)(2 * dVision * 4 / 3); // 1024 (32 x 32)
            Ffn = new MonarchSwiGLUFFN(device, nn, dVision, dFf, $"{layerId}.ffn");
        }

        public Tensor Forward(Tensor x)
        {
            var h1 = _nn.Add(x, Attn.Forward(_nn.RmsNorm(x, Norm1Gamma, $"{_layerId}.n1")), $"{_layerId}.r1");
            return _nn.Add(h1, Ffn.Forward(_nn.RmsNorm(h1, Norm2Gamma, $"{_layerId}.n2")), $"{_layerId}.r2");
        }

        public IEnumerable<Tensor> Parameters()
        {
            yield return Norm1Gamma;
            foreach (var p in Attn.Parameters()) yield return p;
            yield return Norm2Gamma;
            foreach (var p in Ffn.Parameters()) yield return p;
        }

        private static Tensor CreateOnes(VirtualDevice device, int dim, string id)
        {
            var t = new Tensor(new[] { dim }, device, id, requiresGrad: true);
            float[] ones = new float[dim];
            Array.Fill(ones, 1.0f);
            HostSender.ToDevice(ones, t);
            return t;
        }

        public void Dispose()
        {
            Norm1Gamma.Dispose();
            Attn.Dispose();
            Norm2Gamma.Dispose();
            Ffn.Dispose();
        }
    }

    /// <summary>
    /// Гибридный декодер-блок: MonarchBellAttention (GQA) + MonarchSwiGLUFFN.
    /// </summary>
    public class MonarchBellDecoderBlock : IDisposable
    {
        private readonly NnVkGlob _nn;
        private readonly string _layerId;

        public Tensor Norm1Gamma { get; }
        public MonarchBellAttention Attn { get; }
        public Dropout Drop1 { get; }

        public Tensor Norm2Gamma { get; }
        public MonarchSwiGLUFFN Ffn { get; }
        public Dropout Drop2 { get; }

        public MonarchBellDecoderBlock(
            VirtualDevice device, NnVkGlob nn,
            int dModel, int numQHeads = 8, int numKvHeads = 2, float dropout = 0.1f,
            string layerId = "dec")
        {
            _nn = nn;
            _layerId = layerId;

            Norm1Gamma = CreateOnes(device, dModel, $"{layerId}.norm1");
            Attn = new MonarchBellAttention(
                device, nn, dModel, numQHeads: numQHeads, numKvHeads: numKvHeads,
                isCausal: true, useRope: true, layerId: $"{layerId}.attn");
            Drop1 = new Dropout(nn, dropout, $"{layerId}.drop1");

            Norm2Gamma = CreateOnes(device, dModel, $"{layerId}.norm2");
            int dFf = 640; // 20 x 32 — удобно раскладывается для MonarchLinear
            Ffn = new MonarchSwiGLUFFN(device, nn, dModel, dFf, $"{layerId}.ffn");
            Drop2 = new Dropout(nn, dropout, $"{layerId}.drop2");
        }

        public Tensor Forward(Tensor x)
        {
            var h1 = _nn.Add(x, Drop1.Forward(Attn.Forward(_nn.RmsNorm(x, Norm1Gamma, $"{_layerId}.n1"))), $"{_layerId}.r1");
            return _nn.Add(h1, Drop2.Forward(Ffn.Forward(_nn.RmsNorm(h1, Norm2Gamma, $"{_layerId}.n2"))), $"{_layerId}.r2");
        }

        public void SetTraining(bool isTraining)
        {
            Drop1.IsTraining = isTraining;
            Drop2.IsTraining = isTraining;
        }

        public IEnumerable<Tensor> Parameters()
        {
            yield return Norm1Gamma;
            foreach (var p in Attn.Parameters()) yield return p;
            yield return Norm2Gamma;
            foreach (var p in Ffn.Parameters()) yield return p;
        }

        private static Tensor CreateOnes(VirtualDevice device, int dim, string id)
        {
            var t = new Tensor(new[] { dim }, device, id, requiresGrad: true);
            float[] ones = new float[dim];
            Array.Fill(ones, 1.0f);
            HostSender.ToDevice(ones, t);
            return t;
        }

        public void Dispose()
        {
            Norm1Gamma.Dispose();
            Attn.Dispose();
            Norm2Gamma.Dispose();
            Ffn.Dispose();
        }
    }
}
