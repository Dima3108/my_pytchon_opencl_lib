using System;
using cstorchvk.compiler;
using cstorchvk.core;

namespace cstorchvk.nn
{
    public class Linear : IDisposable
    {
        private readonly VirtualDevice _device;
        private readonly NnVkGlob _nn;
        private readonly int _inFeatures;
        private readonly int _outFeatures;
        private readonly string _layerId;

        public Tensor Weight { get; }
        public Tensor Bias { get; }

        public Linear(VirtualDevice device, NnVkGlob nn, int inFeatures, int outFeatures, string layerId)
        {
            _device = device ?? throw new ArgumentNullException(nameof(device));
            _nn = nn ?? throw new ArgumentNullException(nameof(nn));
            _inFeatures = inFeatures;
            _outFeatures = outFeatures;
            _layerId = layerId;

            // 1. Создаем шардированные по столбцам (OutFeatures) тензоры параметров
            Weight = new Tensor(new[] { 1, inFeatures, outFeatures }, _device, $"{layerId}.Weight", requiresGrad: true);
            Bias = new Tensor(new[] { 1, outFeatures }, _device, $"{layerId}.Bias", requiresGrad: true);

            // 2. Инициализация весов методом Xavier / Glorot
            var rand = new Random(42);
            float bound = MathF.Sqrt(6.0f) / MathF.Sqrt(inFeatures + outFeatures);

            float[] hostWeights = new float[Weight.Size];
            for (int i = 0; i < hostWeights.Length; i++)
            {
                hostWeights[i] = (float)(rand.NextDouble() * 2.0 - 1.0) * bound;
            }

            // HostSender сам конвертирует в Half, если VirtualDevice работает в DataType.Float16
            HostSender.ToDevice(hostWeights, Weight);

            // Bias инициализируем нулями на GPU
            _device.FillZero(Bias.DataBuffer);
        }

        public Tensor Forward(Tensor x)
        {
            if (x.Shape[^1] != _inFeatures)
                throw new ArgumentException($"Несоответствие размерностей входа в '{_layerId}': ожидалось {_inFeatures}, получено {x.Shape[^1]}.");

            return _nn.LinearForward(x, Weight, Bias, _layerId);
        }

        public void Dispose()
        {
            Weight.Dispose();
            Bias.Dispose();
        }
    }
}
