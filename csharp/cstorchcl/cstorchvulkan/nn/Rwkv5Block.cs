using System;
using System.Collections.Generic;
using System.Linq;
using cstorchvk.compiler;
using cstorchvk.core;

namespace cstorchvk.nn
{
    /// <summary>
    /// Фиксированное состояние одного слоя RWKV-5 для O(1) инференса (не зависит от длины текста!).
    /// </summary>
    public class Rwkv5LayerState
    {
        public VirtualBuffer TimeShiftPrevX { get; }    // [Batch, ShardDModel]
        public VirtualBuffer ChannelShiftPrevX { get; } // [Batch, ShardDModel]
        public VirtualBuffer WkvMatrixState { get; }    // [Batch, ShardHeads, HeadDim, HeadDim] (FP32)

        public Rwkv5LayerState(VirtualDevice device, int batch, int dModel, int totalHeads, int headDim, string stateId)
        {
            int elemBytes = device.DefaultDataType == DataType.Float16 ? 2 : 4;
            TimeShiftPrevX = device.CreateUniverseBuffer($"{stateId}.ts_x", (long)batch * dModel, elemBytes, MemoryAccess.DeviceOnly);
            ChannelShiftPrevX = device.CreateUniverseBuffer($"{stateId}.cs_x", (long)batch * dModel, elemBytes, MemoryAccess.DeviceOnly);
            WkvMatrixState = device.CreateUniverseBuffer($"{stateId}.wkv_s", (long)batch * totalHeads * headDim * headDim, sizeof(float), MemoryAccess.DeviceOnly);

            Reset(device);
        }

        public void Reset(VirtualDevice device)
        {
            device.FillZero(TimeShiftPrevX);
            device.FillZero(ChannelShiftPrevX);
            device.FillZero(WkvMatrixState);
        }
    }

    public class Rwkv5Block : IDisposable
    {
        private readonly VirtualDevice _device;
        private readonly NnVkGlob _nn;
        private readonly int _dModel;
        private readonly int _numHeads;
        private readonly int _headDim;
        private readonly string _layerId;

        // Нормализация
        public Tensor Norm1Gamma { get; }
        public Tensor Norm2Gamma { get; }
        public Tensor SubNormGamma { get; } // Аналог GroupNorm по головам перед Wo

        // Параметры Time-Mixing
        public Tensor TimeMixR { get; }
        public Tensor TimeMixK { get; }
        public Tensor TimeMixV { get; }
        public Tensor TimeMixG { get; }
        public Tensor TimeDecayW { get; } // [NumHeads, HeadDim] (FP32)
        public Tensor TimeBonusU { get; } // [NumHeads, HeadDim] (FP32)

        public Linear Wr { get; }
        public Linear Wk { get; }
        public Linear Wv { get; }
        public Linear Wg { get; }
        public Linear Wo { get; }

        // Параметры Channel-Mixing
        public Tensor ChannelMixK { get; }
        public Tensor ChannelMixR { get; }
        public Linear FfnWk { get; }
        public Linear FfnWr { get; }
        public Linear FfnWv { get; }

        public Rwkv5Block(
            VirtualDevice device,
            NnVkGlob nn,
            int dModel,
            int numHeads,
            int ffnHiddenDim,
            string layerId = "rwkv0")
        {
            if (dModel % numHeads != 0) throw new ArgumentException("dModel должен делиться на numHeads.");
            if (numHeads % device.DeviceCount != 0) throw new ArgumentException("numHeads должен делиться на число GPU.");

            _device = device;
            _nn = nn;
            _dModel = dModel;
            _numHeads = numHeads;
            _headDim = dModel / numHeads;
            _layerId = layerId;

            if (_headDim > 64)
                throw new ArgumentException($"Компактный WKV-5 поддерживает headDim до 64 (получено: {_headDim}).");

            float[] ones = new float[dModel];
            Array.Fill(ones, 1.0f);
            float[] halfMix = new float[dModel];
            Array.Fill(halfMix, 0.5f);

            Norm1Gamma = new Tensor(ones, new[] { dModel }, device, $"{layerId}.norm1.gamma", requiresGrad: true);
            Norm2Gamma = new Tensor(ones, new[] { dModel }, device, $"{layerId}.norm2.gamma", requiresGrad: true);
            SubNormGamma = new Tensor(ones, new[] { dModel }, device, $"{layerId}.subnorm.gamma", requiresGrad: true);

            TimeMixR = new Tensor(halfMix, new[] { dModel }, device, $"{layerId}.tm.mu_r", requiresGrad: true);
            TimeMixK = new Tensor(halfMix, new[] { dModel }, device, $"{layerId}.tm.mu_k", requiresGrad: true);
            TimeMixV = new Tensor(halfMix, new[] { dModel }, device, $"{layerId}.tm.mu_v", requiresGrad: true);
            TimeMixG = new Tensor(halfMix, new[] { dModel }, device, $"{layerId}.tm.mu_g", requiresGrad: true);

            // Инициализация скорости затухания W и бонуса U (всегда FP32)
            float[] initW = new float[dModel];
            float[] initU = new float[dModel];
            for (int i = 0; i < dModel; i++)
            {
                initW[i] = -5.0f + 8.0f * ((float)i / dModel); // Плавный спектр длин памяти от короткой до длинной
                initU[i] = 0.5f;
            }
            TimeDecayW = new Tensor(initW, new[] { numHeads, _headDim }, device, $"{layerId}.tm.w", requiresGrad: true);
            TimeBonusU = new Tensor(initU, new[] { numHeads, _headDim }, device, $"{layerId}.tm.u", requiresGrad: true);

            Wr = new Linear(device, nn, dModel, dModel, $"{layerId}.tm.wr");
            Wk = new Linear(device, nn, dModel, dModel, $"{layerId}.tm.wk");
            Wv = new Linear(device, nn, dModel, dModel, $"{layerId}.tm.wv");
            Wg = new Linear(device, nn, dModel, dModel, $"{layerId}.tm.wg");
            Wo = new Linear(device, nn, dModel, dModel, $"{layerId}.tm.wo");

            ChannelMixK = new Tensor(halfMix, new[] { dModel }, device, $"{layerId}.cm.mu_k", requiresGrad: true);
            ChannelMixR = new Tensor(halfMix, new[] { dModel }, device, $"{layerId}.cm.mu_r", requiresGrad: true);

            FfnWk = new Linear(device, nn, dModel, ffnHiddenDim, $"{layerId}.cm.wk");
            FfnWr = new Linear(device, nn, dModel, dModel, $"{layerId}.cm.wr");
            FfnWv = new Linear(device, nn, ffnHiddenDim, dModel, $"{layerId}.cm.wv");
        }

        public Tensor Forward(Tensor x, Rwkv5LayerState? state = null)
        {
            int batch = x.Shape.First();
            int seqLen = x.Shape.Skip(1).First();

            // ================================================================
            // 1. TIME-MIXING (WKV-5)
            // ================================================================
            var norm1 = _nn.RmsNorm(x, Norm1Gamma, $"{_layerId}.rms1");

            var xr = _nn.TokenShift(norm1, TimeMixR, state?.TimeShiftPrevX, $"{_layerId}.ts_r");
            var xk = _nn.TokenShift(norm1, TimeMixK, state?.TimeShiftPrevX, $"{_layerId}.ts_k");
            var xv = _nn.TokenShift(norm1, TimeMixV, state?.TimeShiftPrevX, $"{_layerId}.ts_v");
            var xg = _nn.TokenShift(norm1, TimeMixG, state?.TimeShiftPrevX, $"{_layerId}.ts_g");
            if (state != null) _nn.SaveTokenShiftState(norm1, state.TimeShiftPrevX);

            var r = Wr.Forward(xr).View(new[] { batch, seqLen, _numHeads, _headDim });
            var k = Wk.Forward(xk).View(new[] { batch, seqLen, _numHeads, _headDim });
            var v = Wv.Forward(xv).View(new[] { batch, seqLen, _numHeads, _headDim });
            var g = _nn.SiLU(Wg.Forward(xg), $"{_layerId}.gate_silu");

            // Рекуррентное матричное внимание WKV-5 (локально на каждом GPU по головам)
            var wkvOut4D = _nn.Wkv5Forward(r, k, v, TimeDecayW, TimeBonusU, state?.WkvMatrixState, $"{_layerId}.wkv5");
            var wkvOut3D = wkvOut4D.View(new[] { batch, seqLen, _dModel });

            var normedWkv = _nn.RmsNorm(wkvOut3D, SubNormGamma, $"{_layerId}.sub_rms");
            var gatedOut = _nn.Mul(normedWkv, g, $"{_layerId}.tm_gate_mul");
            var h = _nn.Add(x, Wo.Forward(gatedOut), $"{_layerId}.res1");

            // ================================================================
            // 2. CHANNEL-MIXING
            // ================================================================
            var norm2 = _nn.RmsNorm(h, Norm2Gamma, $"{_layerId}.rms2");

            var cxk = _nn.TokenShift(norm2, ChannelMixK, state?.ChannelShiftPrevX, $"{_layerId}.cs_k");
            var cxr = _nn.TokenShift(norm2, ChannelMixR, state?.ChannelShiftPrevX, $"{_layerId}.cs_r");
            if (state != null) _nn.SaveTokenShiftState(norm2, state.ChannelShiftPrevX);

            // Squared ReLU: ReLU(x)^2 = Mul(ReLU(x), ReLU(x)) — собирается из ваших готовых ядер!
            var kAct = _nn.ReLU(FfnWk.Forward(cxk), $"{_layerId}.cm_relu");
            var kSq = _nn.Mul(kAct, kAct, $"{_layerId}.cm_sq");

            var kvProj = FfnWv.Forward(kSq);
            var rGate = _nn.Sigmoid(FfnWr.Forward(cxr), $"{_layerId}.cm_sig");

            var cmOut = _nn.Mul(kvProj, rGate, $"{_layerId}.cm_mul");
            return _nn.Add(h, cmOut, $"{_layerId}.res2");
        }

        public IEnumerable<Tensor> Parameters()
        {
            yield return Norm1Gamma; yield return Norm2Gamma; yield return SubNormGamma;
            yield return TimeMixR; yield return TimeMixK; yield return TimeMixV; yield return TimeMixG;
            yield return TimeDecayW; yield return TimeBonusU;

            yield return Wr.Weight; yield return Wr.Bias;
            yield return Wk.Weight; yield return Wk.Bias;
            yield return Wv.Weight; yield return Wv.Bias;
            yield return Wg.Weight; yield return Wg.Bias;
            yield return Wo.Weight; yield return Wo.Bias;

            yield return ChannelMixK; yield return ChannelMixR;
            yield return FfnWk.Weight; yield return FfnWk.Bias;
            yield return FfnWr.Weight; yield return FfnWr.Bias;
            yield return FfnWv.Weight; yield return FfnWv.Bias;
        }

        public void Dispose()
        {
            Norm1Gamma.Dispose(); Norm2Gamma.Dispose(); SubNormGamma.Dispose();
            TimeMixR.Dispose(); TimeMixK.Dispose(); TimeMixV.Dispose(); TimeMixG.Dispose();
            TimeDecayW.Dispose(); TimeBonusU.Dispose();
            Wr.Dispose(); Wk.Dispose(); Wv.Dispose(); Wg.Dispose(); Wo.Dispose();
            ChannelMixK.Dispose(); ChannelMixR.Dispose();
            
FfnWk.Dispose(); FfnWr.Dispose(); FfnWv.Dispose();
        }
    }
}