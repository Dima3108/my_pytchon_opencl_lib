using System;
using System.Collections.Generic;
using cstorchvk.compiler;
using cstorchvk.core;

namespace cstorchvk.nn
{


  
    
        public class ModelInputLayer : IDisposable
        {
            private readonly VirtualDevice _device;
            private readonly NnVkGlob _nn;
            private readonly string _layerId;
            private readonly Random _rng = new Random(1337);

            public Embedding TokenEmbeddings { get; }
            public Tensor NormGamma { get; } // Форма: [dModel], шардируется по ShardDim

            /// <summary>
            /// Включает/выключает добавление NEFTune-шума при прямом проходе.
            /// </summary>
            public bool IsTraining { get; set; } = true;

            /// <summary>
            /// Амплитуда NEFTune-шума (рекомендуемое значение: 5.0f; 0.0f — отключить).
            /// </summary>
            public float NoiseAlpha { get; set; }

            public ModelInputLayer(
                VirtualDevice device,
                NnVkGlob nn,
                int vocabSize,
                int dModel,
                string layerId = "input",
                float noiseAlpha = 5.0f)
            {
                if (dModel % device.DeviceCount != 0)
                    throw new ArgumentException($"dModel ({dModel}) должен делиться на число GPU ({device.DeviceCount}).");

                _device = device;
                _nn = nn;
                _layerId = layerId;
                NoiseAlpha = noiseAlpha;

                TokenEmbeddings = new Embedding(device, nn, vocabSize, dModel, $"{layerId}.emb");

                // Веса RMSNorm инициализируются единицами (1.0f)
                NormGamma = new Tensor(new[] { dModel }, device, $"{layerId}.norm_gamma", requiresGrad: true);
                float[] ones = new float[dModel];
                Array.Fill(ones, 1.0f);
                HostSender.ToDevice(ones, NormGamma);
            }

            public Tensor Forward(int[] tokenIds, int[] batchSeqShape)
            {
                var emb = TokenEmbeddings.Forward(tokenIds, batchSeqShape);

                // Добавляем равномерный NEFTune-шум только в режиме обучения
                if (IsTraining && NoiseAlpha > 0.0f && batchSeqShape.Length >= 2)
                {
                    int seqLen = batchSeqShape[1];
                    int dModel = emb.Shape[^1];
                    float scale = NoiseAlpha / MathF.Sqrt((float)seqLen * dModel);

                    float[] noiseData = new float[emb.Size];
                    for (int i = 0; i < noiseData.Length; i++)
                    {
                        noiseData[i] = (float)(_rng.NextDouble() * 2.0 - 1.0) * scale;
                    }

                    var noiseTensor = new Tensor(noiseData, emb.Shape, _device, $"{_layerId}.neft_noise", requiresGrad: false);
                    emb = _nn.Add(emb, noiseTensor, $"{_layerId}.add_noise");
                }

                return _nn.RmsNorm(emb, NormGamma, $"{_layerId}.norm");
            }

            public IEnumerable<Tensor> Parameters()
            {
                yield return TokenEmbeddings.Weight;
                yield return NormGamma;
            }

            public void Dispose()
            {
                TokenEmbeddings.Dispose();
                NormGamma.Dispose();
            }
        }
    }


