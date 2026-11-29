using System;
using System.Collections.Generic;
using cstorchvk.compiler;
using cstorchvk.core;

namespace cstorchvk.optim
{
    public class AdamW
    {
        private readonly VirtualDevice _device;
        private readonly NnVkGlob _nn;
        private readonly List<Tensor> _parameters;

        private readonly Dictionary<string, VirtualBuffer> _mStates = new();
        private readonly Dictionary<string, VirtualBuffer> _vStates = new();

        public float LearningRate { get; set; }
        public float Beta1 { get; }
        public float Beta2 { get; }
        public float Eps { get; }
        public float WeightDecay { get; }
        public int StepCount { get; private set; }

        public AdamW(
            VirtualDevice device,
            NnVkGlob nn,
            IEnumerable<Tensor> parameters,
            float lr = 1e-3f,
            float beta1 = 0.9f,
            float beta2 = 0.999f,
            float eps = 1e-8f,
            float weightDecay = 0.01f)
        {
            _device = device ?? throw new ArgumentNullException(nameof(device));
            _nn = nn ?? throw new ArgumentNullException(nameof(nn));
            _parameters = new List<Tensor>(parameters ?? throw new ArgumentNullException(nameof(parameters)));

            LearningRate = lr;
            Beta1 = beta1;
            Beta2 = beta2;
            Eps = eps;
            WeightDecay = weightDecay;
            StepCount = 0;

            InitializeStates();
        }

        private void InitializeStates()
        {
            foreach (var param in _parameters)
            {
                if (!param.RequiresGrad) continue;

                // Моменты m и v всегда создаём в FP32 (sizeof(float) = 4), даже если модель в FP16!
                // Чтобы шардирование совпадало с param.DataBuffer, передаём то же число элементов.
                var mBuf = _device.CreateUniverseBuffer($"{param.TensorID}_adam_m", param.Size, sizeof(float), MemoryAccess.DeviceOnly);
                var vBuf = _device.CreateUniverseBuffer($"{param.TensorID}_adam_v", param.Size, sizeof(float), MemoryAccess.DeviceOnly);

                _device.FillZero(mBuf);
                _device.FillZero(vBuf);

                _mStates[param.TensorID] = mBuf;
                _vStates[param.TensorID] = vBuf;
            }
        }

        public void Step()
        {
            StepCount++;

            foreach (var param in _parameters)
            {
                if (!param.RequiresGrad || param.Grad == null) continue;

                var mBuf = _mStates[param.TensorID];
                var vBuf = _vStates[param.TensorID];

                // Не применяем weightDecay к 1D/векторным параметрам (Bias и RMSNorm.Gamma), как в PyTorch
                float effectiveWd = (param.Shape.Length <= 1 || (param.Shape.Length == 2 && param.Shape[0] == 1))
                    ? 0.0f
                    : WeightDecay;

                _nn.AdamWStep(param, mBuf, vBuf, LearningRate, Beta1, Beta2, Eps, effectiveWd, StepCount);
            }
        }

        public void ZeroGrad()
        {
            foreach (var param in _parameters)
            {
                if (param.RequiresGrad && param.Grad != null)
                {
                    _device.FillZero(param.Grad.DataBuffer);
                }
            }
        }
    }
}
