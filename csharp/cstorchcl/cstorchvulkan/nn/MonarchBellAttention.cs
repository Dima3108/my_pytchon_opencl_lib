using System;
using System.Collections.Generic;
using cstorchvk.compiler;
using cstorchvk.core;
using MonarchLinear = cstorchvk.nn.MonarchLinear;
namespace cstorchvk.nn
{
    /// <summary>
    /// Гибридный блок внимания с GQA:
    /// - Проекции Q, K, V, Out на универсальном MonarchLinear (экономия параметров в 6-12 раз).
    /// - Внимание на BellFlashAttention с колоколообразной функцией f(x) = e^x / (1 + c^x).
    /// </summary>



   
    
        /// <summary>
        /// Гибридный блок внимания с GQA:
        /// - Проекции Q, K, V, Out на универсальном MonarchLinear.
        /// - Внимание на BellFlashAttention с колоколообразной функцией f(x) = e^x / (1 + c^x).
        /// </summary>
        public class MonarchBellAttention : IDisposable
        {
            private readonly VirtualDevice _device;
            private readonly NnVkGlob _nn;
            private readonly int _dModel;
            private readonly int _numQHeads;
            private readonly int _numKvHeads;
            private readonly int _headDim;
            private readonly bool _isCausal;
            private readonly bool _useRope;
            private readonly float _ropeTheta;
            private readonly float _baseC;
            private readonly string _layerId;

            public MonarchLinear Wq { get; }
            public MonarchLinear Wk { get; }
            public MonarchLinear Wv { get; }
            public MonarchLinear Wo { get; }

            public MonarchBellAttention(
                VirtualDevice device,
                NnVkGlob nn,
                int dModel,
                int numQHeads,
                int? numKvHeads = null,
                bool isCausal = true,
                bool useRope = true,
                float ropeTheta = 10000.0f,
                float baseC = 1.7f * MathF.E,
                string layerId = "monarch_bell_attn")
            {
                int kvHeads = numKvHeads ?? numQHeads;

                if (dModel % numQHeads != 0)
                    throw new ArgumentException($"dModel ({dModel}) должен делиться на numQHeads ({numQHeads}) без остатка.");
                if (numQHeads % kvHeads != 0)
                    throw new ArgumentException($"numQHeads ({numQHeads}) должен делиться на numKvHeads ({kvHeads}) без остатка.");
                if (kvHeads % device.DeviceCount != 0)
                    throw new ArgumentException($"Число голов KV ({kvHeads}) должно быть кратно числу GPU ({device.DeviceCount}).");

                _device = device;
                _nn = nn;
                _dModel = dModel;
                _numQHeads = numQHeads;
                _numKvHeads = kvHeads;
                _headDim = dModel / numQHeads;
                _isCausal = isCausal;
                _useRope = useRope;
                _ropeTheta = ropeTheta;
                _baseC = baseC;
                _layerId = layerId;

                if (_headDim > 128)
                    throw new ArgumentException($"BellFlashAttention поддерживает headDim до 128 (получено: {_headDim}).");

                int kvDim = _numKvHeads * _headDim;

                Wq = new MonarchLinear(device, nn, dModel, dModel, hasBias: false, $"{layerId}.wq");
                Wk = new MonarchLinear(device, nn, dModel, kvDim, hasBias: false, $"{layerId}.wk");
                Wv = new MonarchLinear(device, nn, dModel, kvDim, hasBias: false, $"{layerId}.wv");
                Wo = new MonarchLinear(device, nn, dModel, dModel, hasBias: false, $"{layerId}.wo");
            }

            public Tensor Forward(Tensor x, uint posOffset = 0)
            {
                int batch = x.Shape.First();
                int seqLen = x.Shape.Skip(1).First();

                var qProj = Wq.Forward(x);
                var kProj = Wk.Forward(x);
                var vProj = Wv.Forward(x);

                var q4D = qProj.View(new[] { batch, seqLen, _numQHeads, _headDim });
                var k4D = kProj.View(new[] { batch, seqLen, _numKvHeads, _headDim });
                var v4D = vProj.View(new[] { batch, seqLen, _numKvHeads, _headDim });

                var qHeads = _nn.Permute(q4D, new[] { 0, 2, 1, 3 }, shardedAxis: 2, $"{_layerId}.perm_q");
                var kHeads = _nn.Permute(k4D, new[] { 0, 2, 1, 3 }, shardedAxis: 2, $"{_layerId}.perm_k");
                var vHeads = _nn.Permute(v4D, new[] { 0, 2, 1, 3 }, shardedAxis: 2, $"{_layerId}.perm_v");

                Tensor qReady = qHeads;
                Tensor kReady = kHeads;
                if (_useRope)
                {
                    qReady = _nn.ApplyRoPE(qHeads, posOffset, _ropeTheta, isBackward: false, $"{_layerId}.rope_q");
                    kReady = _nn.ApplyRoPE(kHeads, posOffset, _ropeTheta, isBackward: false, $"{_layerId}.rope_k");
                }

                var attnHeads = _nn.BellFlashAttention(
                    qReady,
                    kReady,
                    vHeads,
                    isCausal: _isCausal,
                    baseC: _baseC,
                    posOffset: (int)posOffset,
                    layerId: $"{_layerId}.bell_fa");

                var attnPerm = _nn.Permute(attnHeads, new[] { 0, 2, 1, 3 }, shardedAxis: 1, $"{_layerId}.perm_out");
                var attn3D = attnPerm.View(new[] { batch, seqLen, _dModel });

                return Wo.Forward(attn3D);
            }

            public IEnumerable<Tensor> Parameters()
            {
                foreach (var p in Wq.Parameters()) yield return p;
                foreach (var p in Wk.Parameters()) yield return p;
                foreach (var p in Wv.Parameters()) yield return p;
                foreach (var p in Wo.Parameters()) yield return p;
            }

            public void Dispose()
            {
                Wq.Dispose();
                Wk.Dispose();
                Wv.Dispose();
                Wo.Dispose();
            }
        }
    }


    /// <summary>
    /// SwiGLU FFN-блок на базе универсального прямоугольного MonarchLinear.
    /// </summary>
    public class MonarchSwiGLUFFN : IDisposable
    {
        private readonly NnVkGlob _nn;
        private readonly string _layerId;

        public cstorchvk.nn. MonarchLinear W1 { get; } // Gate: [dModel -> dFf]
        public MonarchLinear W3 { get; } // Up:   [dModel -> dFf]
        public MonarchLinear W2 { get; } // Down: [dFf -> dModel]

        public MonarchSwiGLUFFN(VirtualDevice device, NnVkGlob nn, int dModel, int dFf, string layerId = "monarch_ffn")
        {
            _nn = nn;
            _layerId = layerId;

            W1 = new MonarchLinear(device, nn, dModel, dFf, hasBias: false, $"{layerId}.w1");
            W3 = new MonarchLinear(device, nn, dModel, dFf, hasBias: false, $"{layerId}.w3");
            W2 = new MonarchLinear(device, nn, dFf, dModel, hasBias: false, $"{layerId}.w2");
        }

        public Tensor Forward(Tensor x)
        {
            var gate = _nn.SiLU(W1.Forward(x), $"{_layerId}.silu");
            var up = W3.Forward(x);
            var hidden = _nn.Mul(gate, up, $"{_layerId}.mul");
            return W2.Forward(hidden);
        }

        public IEnumerable<Tensor> Parameters()
        {
            foreach (var p in W1.Parameters()) yield return p;
            foreach (var p in W3.Parameters()) yield return p;
            foreach (var p in W2.Parameters()) yield return p;
        }

        public void Dispose()
        {
            W1.Dispose();
            W3.Dispose();
            W2.Dispose();
        }
    }

