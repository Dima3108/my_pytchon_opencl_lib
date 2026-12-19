using cstorchvk.compiler;
using cstorchvk.core;
using cstorchvk.nn;

using System;
using System.Collections.Generic;
using System.Text;

namespace cstorchvulkan.nn
{
    public class MonarchImageReadLanguageModel : IDisposable
    {
        private readonly NnVkGlob _nn;

        public MonarchPatchEmbedding PatchEmbed { get; }
        public MonarchVisionEncoderBlock[] VisionLayers { get; }
        public MonarchMultimodalProjector Projector { get; }

        public  ModelInputLayer TextInput { get; }
        public MonarchBellDecoderBlock[] DecoderLayers { get; }
        public Tensor FinalNormGamma { get; }
        // После PixelUnshuffle 2x2
        public int NumVisualTokens => PatchEmbed.NumPatches/4;

        public MonarchImageReadLanguageModel(
            VirtualDevice device, NnVkGlob nn, int vocabSize,
            int imageSize = 224, int patchSize = 16,
            int dVision = 384, int visionHeads = 6, int numVisionLayers = 4,
            int dModel = 256, int numQHeads = 8, int numKvHeads = 2, int numDecoderLayers = 6,
            float dropout = 0.1f)
        {
            _nn = nn;

            PatchEmbed = new MonarchPatchEmbedding(device, nn, imageSize, patchSize, dVision, "mvlm.patch_embed");
            VisionLayers = new MonarchVisionEncoderBlock[numVisionLayers];
            for (int i = 0; i < numVisionLayers; i++)
                VisionLayers[i] = new MonarchVisionEncoderBlock(device, nn, dVision, visionHeads, $"mvlm.vit_{i}");

            Projector = new MonarchMultimodalProjector(device, nn, dVision, dModel, gridSize: imageSize / patchSize, layerId: "mvlm.projector");
            TextInput = new cstorchvk.nn.ModelInputLayer(device, nn, vocabSize, dModel, "mvlm.text_in");

            DecoderLayers = new MonarchBellDecoderBlock[numDecoderLayers];
            for (int i = 0; i < numDecoderLayers; i++)
                DecoderLayers[i] = new MonarchBellDecoderBlock(device, nn, dModel, numQHeads, numKvHeads, dropout, $"mvlm.dec_{i}");

            FinalNormGamma = new Tensor(new[] { dModel }, device, "mvlm.final_norm", requiresGrad: true);
            float[] ones = new float[dModel];
            Array.Fill(ones, 1.0f);
            HostSender.ToDevice(ones, FinalNormGamma);
        }

        public Tensor Forward(float[] imagePatchesBatch, int[] textTokenIdsBatch, int batchSize, int seqLen)
        {
            var vis = PatchEmbed.Forward(imagePatchesBatch, batchSize);
            for (int i = 0; i < VisionLayers.Length; i++)
                vis = VisionLayers[i].Forward(vis);

            var visTokens = Projector.Forward(vis);
            var txtTokens = TextInput.Forward(textTokenIdsBatch, new[] { batchSize, seqLen });
            var seq = _nn.ConcatTokens(visTokens, txtTokens, "mvlm.concat");

            for (int i = 0; i < DecoderLayers.Length; i++)
                seq = DecoderLayers[i].Forward(seq);

            seq = _nn.RmsNorm(seq, FinalNormGamma, "mvlm.final_norm_out");
            return _nn.TiedLinearForward(seq, TextInput.TokenEmbeddings.Weight, "mvlm.lm_head");
        }


        public void Train() { TextInput.IsTraining = true; foreach (var d in DecoderLayers) d.SetTraining(true); }
        public void Eval() { TextInput.IsTraining = false; foreach (var d in DecoderLayers) d.SetTraining(false); }

        public List<Tensor> Parameters()
        {
            var list = new List<Tensor>();
            list.AddRange(PatchEmbed.Parameters());
            foreach (var v in VisionLayers) list.AddRange(v.Parameters());
            list.AddRange(Projector.Parameters());
            list.AddRange(TextInput.Parameters());
            foreach (var d in DecoderLayers) list.AddRange(d.Parameters());
            list.Add(FinalNormGamma);
            return list;
        }

        public void Dispose()
        {
            PatchEmbed.Dispose();
            foreach (var v in VisionLayers) v.Dispose();
            Projector.Dispose();
            TextInput.Dispose();
            foreach (var d in DecoderLayers) d.Dispose();
            FinalNormGamma.Dispose();
        }
    }

}
