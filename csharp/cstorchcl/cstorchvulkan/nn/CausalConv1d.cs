using System;
using System.Collections.Generic;
using cstorchvk.compiler;
using cstorchvk.core;

namespace cstorchvk.nn
{
    public class CausalConv1d : IDisposable
    {
        private readonly VirtualDevice _device;
        private readonly NnVkGlob _nn;
        private readonly string _layerId;

        public Tensor Weight { get; }
        public Tensor Bias { get; }

        public CausalConv1d(VirtualDevice device, NnVkGlob nn, int dModel, int kernelSize = 4, string layerId = "conv1d")
        {
            if (dModel % device.DeviceCount != 0)
                throw new ArgumentException($"dModel ({dModel}) должен делиться на число GPU ({device.DeviceCount}).");

            _device = device;
            _nn = nn;
            _layerId = layerId;

            Weight = new Tensor(new[] { dModel, kernelSize }, device, $"{layerId}.weight", requiresGrad: true);
            Bias = new Tensor(new[] { dModel }, device, $"{layerId}.bias", requiresGrad: true);

            // Равномерная инициализация в стиле PyTorch Conv1d: U(-1/sqrt(k), 1/sqrt(k))
            float bound = 1.0f / MathF.Sqrt(kernelSize);
            var rand = new Random(42);
            float[] hostW = new float[Weight.Size];
            for (int i = 0; i < hostW.Length; i++)
                hostW[i] = (float)(rand.NextDouble() * 2.0 * bound - bound);
           
            HostSender.ToDevice(hostW, Weight);
            device.FillZero(Bias.DataBuffer);
        }

        public Tensor Forward(Tensor x)
            => _nn.CausalConv1dForward(x, Weight, Bias, _layerId);

        public IEnumerable<Tensor> Parameters()
        {
            yield return Weight;
            yield return Bias;
        }

        public void Dispose()
        {
            Weight.Dispose();
            Bias.Dispose();
        }
    }
}
