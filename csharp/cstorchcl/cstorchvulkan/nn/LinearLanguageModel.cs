using cstorchvk.compiler;
using cstorchvk.core;

namespace cstorchvk.nn
{
    public class LinearLanguageModel : IDisposable
    {
        private readonly VirtualDevice _device;
        private readonly NnVkGlob _nn;

        public ModelInputLayer InputLayer { get; }
        public DeepLinearBlock[] Layers { get; }
        public Tensor FinalNormGamma { get; } // [dModel]

        public LinearLanguageModel(
            VirtualDevice device,
            NnVkGlob nn,
            int vocabSize,
            int dModel = 128,
            int dState = 70,
            int numLayers = 4,
            float dropout = 0.1f)
        {
            _device = device;
            _nn = nn;

            InputLayer = new ModelInputLayer(device, nn, vocabSize, dModel, "llm.input");

            Layers = new DeepLinearBlock[numLayers];
            for (int i = 0; i < numLayers; i++)
            {
                Layers[i] = new DeepLinearBlock(device, nn, dModel, dState, dropout, $"llm.layer_{i}");

            }

            FinalNormGamma = new Tensor(new[] { dModel }, device, "llm.final_norm_gamma", requiresGrad: true);
            float[] ones = new float[dModel];
            Array.Fill(ones, 1.0f);
            HostSender.ToDevice(ones, FinalNormGamma);
        }

        /// <summary>
        /// Прямой проход модели. Возвращает логиты формы [Batch, SeqLen, VocabSize] (шардированы по VocabSize).
        /// Массив hiddenStates обновляется на месте (передайте null при начале новой последовательности).
        /// </summary>
        public Tensor Forward(int[] tokenIds, int[] batchSeqShape, ref VirtualBuffer?[]? hiddenStates)
        {
            if (hiddenStates == null || hiddenStates.Length != Layers.Length)
            {
                hiddenStates = new VirtualBuffer?[Layers.Length];
            }

            var x = InputLayer.Forward(tokenIds, batchSeqShape);
            //Console.WriteLine($"[FP16 CHECK] InputLayer  max = {HostReturner.ToCpu(x).Max(MathF.Abs)}");
            //Console.WriteLine("\n\n");
            for (int i = 0; i < Layers.Length; i++)
            {
                x = Layers[i].Forward(x, ref hiddenStates[i]);
              //  if (i ==1) Console.WriteLine($"[FP16 CHECK] Layer {i} max = {HostReturner.ToCpu(x).Max(MathF.Abs)}");
            }
            //Console.WriteLine("\n\n");
            //Console.WriteLine($"[FP16 CHECK] После прогона линейных слоев: max = {HostReturner.ToCpu(x).Max(MathF.Abs)}");
            x = _nn.RmsNorm(x, FinalNormGamma, "llm.final_norm");
            //Console.WriteLine($"[FP16 CHECK] RSNorm  max = {HostReturner.ToCpu(x).Max(MathF.Abs)}");
            // Tied LM Head: умножаем x на транспонированные веса эмбеддингов без создания отдельного слоя
            return _nn.TiedLinearForward(x, InputLayer.TokenEmbeddings.Weight, "llm.lm_head");
        }

        public void Train() => SetTraining(true);
        public void Eval() => SetTraining(false);

        private void SetTraining(bool isTraining)
        {
            foreach (var layer in Layers)
                layer.SetTraining(isTraining);
        }

        public List<Tensor> Parameters()
        {
            var list = new List<Tensor>();
            list.AddRange(InputLayer.Parameters());
            foreach (var layer in Layers)
                list.AddRange(layer.Parameters());
            list.Add(FinalNormGamma);
            return list;
        }

        public void Dispose()
        {
            InputLayer.Dispose();
            foreach (var layer in Layers)
                layer.Dispose();
            FinalNormGamma.Dispose();
        }
    }
}
