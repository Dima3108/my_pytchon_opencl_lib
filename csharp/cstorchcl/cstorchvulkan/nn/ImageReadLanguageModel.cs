using System;
using System.Collections.Generic;
using cstorchvk.compiler;
using cstorchvk.core;

namespace cstorchvk.nn
{
    public class VisionEncoderBlock : IDisposable
    {
        private readonly NnVkGlob _nn;
        private readonly string _layerId;

        public Tensor Norm1Gamma { get; }
        public MultiHeadAttention Attn { get; }
        public Tensor Norm2Gamma { get; }
        public SwiGLUFFN Ffn { get; }

        public VisionEncoderBlock(VirtualDevice device, NnVkGlob nn, int dVision, int numHeads = 6, string layerId = "vit")
        {
            _nn = nn;
            _layerId = layerId;

            Norm1Gamma = CreateOnes(device, dVision, $"{layerId}.norm1");
            // Двунаправленное внимание: каждый патч видит всю картинку целиком!
            Attn = new MultiHeadAttention(device, nn, dVision, numHeads, isCausal: false, layerId: $"{layerId}.attn");

            Norm2Gamma = CreateOnes(device, dVision, $"{layerId}.norm2");
            int rawDff = (int)(2 * dVision * 4 / 3);
            int align = device.DeviceCount * 16;
            int dFf = ((rawDff + align - 1) / align) * align;
            Ffn = new SwiGLUFFN(device, nn, dVision, dFf, $"{layerId}.ffn");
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
    /// Специализированная Image-to-Text языковая модель.
    /// Принимает нарезанные RGB-патчи картинки и ID текстовых токенов,
    /// возвращает логиты только для текстовой части [1, TextSeqLen, VocabSize] (или всей последовательности).
    /// </summary>
    public class ImageReadLanguageModel : IDisposable
    {
        private readonly VirtualDevice _device;
        private readonly NnVkGlob _nn;

        public PatchEmbedding PatchEmbed { get; }
        public VisionEncoderBlock[] VisionLayers { get; }
        public MultimodalProjector Projector { get; }

        public ModelInputLayer TextInput { get; }
        public DeepLinearBlock[] DecoderLayers { get; }
        public Tensor FinalNormGamma { get; }

        public int NumVisualTokens => PatchEmbed.NumPatches;

        public ImageReadLanguageModel(
            VirtualDevice device,
            NnVkGlob nn,
            int vocabSize,
            int imageSize = 224,
            int patchSize = 16,
            int dVision = 384,
            int visionHeads = 6,
            int numVisionLayers = 4,
            int dModel = 300,
            int dState = 50,
            int numDecoderLayers = 8,
            float dropout = 0.1f)
        {
            _device = device;
            _nn = nn;

            // 1. Визуальная ветка (Native Pixel Patches -> Bi-directional ViT -> Projector)
            PatchEmbed = new PatchEmbedding(device, nn, imageSize, patchSize, dVision, "vlm.patch_embed");

            VisionLayers = new VisionEncoderBlock[numVisionLayers];
            for (int i = 0; i < numVisionLayers; i++)
                VisionLayers[i] = new VisionEncoderBlock(device, nn, dVision, visionHeads, $"vlm.vit_{i}");

            Projector = new MultimodalProjector(device, nn, dVision, dModel, "vlm.projector");

            // 2. Текстово-мультимодальный декодер
            TextInput = new ModelInputLayer(device, nn, vocabSize, dModel, "vlm.text_in");

            DecoderLayers = new DeepLinearBlock[numDecoderLayers];
            for (int i = 0; i < numDecoderLayers; i++)
                DecoderLayers[i] = new DeepLinearBlock(device, nn, dModel, dState, dropout, $"vlm.dec_{i}");

            FinalNormGamma = new Tensor(new[] { dModel }, device, "vlm.final_norm", requiresGrad: true);
            float[] ones = new float[dModel];
            Array.Fill(ones, 1.0f);
            HostSender.ToDevice(ones, FinalNormGamma);
        }

        /// <summary>
        /// Кодирует изображение один раз (удобно вызывать 1 раз перед циклом авторегрессионной генерации ответа!).
        /// </summary>
        public Tensor EncodeImage(float[] imagePatchesHost)
        {
            var vis = PatchEmbed.Forward(imagePatchesHost, batchSize: 1);
            for (int i = 0; i < VisionLayers.Length; i++)
                vis = VisionLayers[i].Forward(vis);

            return Projector.Forward(vis); // [1, NumPatches, dModel]
        }
        /// <summary>
        /// Прямой проход ТОЛЬКО для текста (без картинки).
        /// Используется для быстрого языкового прогрева (Text-Only Pretrain) декодера.
        /// </summary>
        public Tensor ForwardTextOnly(int[] textTokenIds)
        {
            var x = TextInput.Forward(textTokenIds, new[] { 1, textTokenIds.Length });

            VirtualBuffer?[]? localStates = new VirtualBuffer?[DecoderLayers.Length];
            for (int i = 0; i < DecoderLayers.Length; i++)
                x = DecoderLayers[i].Forward(x, ref localStates[i]);

            x = _nn.RmsNorm(x, FinalNormGamma, "vlm.final_norm_text");
            return _nn.TiedLinearForward(x, TextInput.TokenEmbeddings.Weight, "vlm.lm_head_text");
        }


        /// <summary>
        /// Полный прямой проход Image-to-Text: склеивает [VisualTokens, TextTokens] и предсказывает логиты [1, NumPatches + SeqLen, VocabSize].
        /// При обучении в targetIds для первых NumPatches позиций и токенов вопроса ставится padId!
        /// </summary>
        public Tensor Forward(float[] imagePatchesHost, int[] textTokenIds)
        {
            var visTokens = EncodeImage(imagePatchesHost);
            var txtTokens = TextInput.Forward(textTokenIds, new[] { 1, textTokenIds.Length });

            var multimodalSeq = _nn.ConcatTokens(visTokens, txtTokens, "vlm.concat");

            // Для Image-to-Text состояние памяти инициализируется с нуля для каждой новой картинки
            VirtualBuffer?[]? localStates = new VirtualBuffer?[DecoderLayers.Length];
            var x = multimodalSeq;
            for (int i = 0; i < DecoderLayers.Length; i++)
                x = DecoderLayers[i].Forward(x, ref localStates[i]);

            x = _nn.RmsNorm(x, FinalNormGamma, "vlm.final_norm_out");
            return _nn.TiedLinearForward(x, TextInput.TokenEmbeddings.Weight, "vlm.lm_head");
        }

        public void Train() => SetTraining(true);
        public void Eval() => SetTraining(false);

        private void SetTraining(bool isTraining)
        {
            foreach (var layer in DecoderLayers)
                layer.SetTraining(isTraining);
        }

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
