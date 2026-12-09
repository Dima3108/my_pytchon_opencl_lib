using System;
using System.Collections.Generic;
using System.Linq;
using cstorchvk.compiler;
using cstorchvk.core;

namespace cstorchvk.nn
{
    public class MultiHeadAttention : IDisposable
    {
        private readonly VirtualDevice _device;
        private readonly NnVkGlob _nn;
        private readonly int _dModel;
        private readonly int _numHeads;
        private readonly int _headDim;
        private readonly bool _isCausal;
        private readonly float _ropeTheta;
        private readonly string _layerId;

        public Linear Wq { get; }
        public Linear Wk { get; }
        public Linear Wv { get; }
        public Linear Wo { get; }

        public MultiHeadAttention(
            VirtualDevice device,
            NnVkGlob nn,
            int dModel,
            int numHeads,
            bool isCausal = true,
            float ropeTheta = 10000.0f,
            string layerId = "mha")
        {
            if (dModel % numHeads != 0)
                throw new ArgumentException($"dModel ({dModel}) должен делиться на numHeads ({numHeads}) без остатка.");
            if (numHeads % device.DeviceCount != 0)
                throw new ArgumentException($"Для Tensor Parallel число голов ({numHeads}) должно быть кратно числу GPU ({device.DeviceCount}).");

            _device = device;
            _nn = nn;
            _dModel = dModel;
            _numHeads = numHeads;
            _headDim = dModel / numHeads;
            _isCausal = isCausal;
            _ropeTheta = ropeTheta;
            _layerId = layerId;

            if (_headDim > 128 || _headDim % 16 != 0)
                throw new ArgumentException($"FlashAttention поддерживает headDim до 128, кратный 16 (получено: {_headDim}).");

            Wq = new Linear(device, nn, dModel, dModel, $"{layerId}.wq");
            Wk = new Linear(device, nn, dModel, dModel, $"{layerId}.wk");
            Wv = new Linear(device, nn, dModel, dModel, $"{layerId}.wv");
            Wo = new Linear(device, nn, dModel, dModel, $"{layerId}.wo");
        }

        // В классе MultiHeadAttention:
        public Tensor Forward(Tensor x, uint posOffset = 0, KVCache? kvCache = null, int layerIndex = 0)
        {
            int batch = x.Shape.First();
            int seqLen = x.Shape.Skip(1).First();

            uint effectivePosOffset = kvCache != null ? (uint)kvCache.CurrentSeqLen : posOffset;

            var qProj = Wq.Forward(x);
            var kProj = Wk.Forward(x);
            var vProj = Wv.Forward(x);

            var q4D = qProj.View(new[] { batch, seqLen, _numHeads, _headDim });
            var k4D = kProj.View(new[] { batch, seqLen, _numHeads, _headDim });
            var v4D = vProj.View(new[] { batch, seqLen, _numHeads, _headDim });

            var qHeads = _nn.Permute(q4D, new[] { 0, 2, 1, 3 }, shardedAxis: 2, $"{_layerId}.perm_q");
            var kHeads = _nn.Permute(k4D, new[] { 0, 2, 1, 3 }, shardedAxis: 2, $"{_layerId}.perm_k");
            var vHeads = _nn.Permute(v4D, new[] { 0, 2, 1, 3 }, shardedAxis: 2, $"{_layerId}.perm_v");

            var qRope = _nn.ApplyRoPE(qHeads, effectivePosOffset, _ropeTheta, isBackward: false, $"{_layerId}.rope_q");
            var kRope = _nn.ApplyRoPE(kHeads, effectivePosOffset, _ropeTheta, isBackward: false, $"{_layerId}.rope_k");

            Tensor attnHeads;
            if (kvCache != null)
            {
                if (batch != 1)
                    throw new NotSupportedException("KVCache в текущей версии поддерживает генерацию с batch = 1.");

                // 1. Записываем новые K и V в кэш
                _nn.WriteKvCache(
                    kRope,
                    vHeads,
                    kvCache.Keys[layerIndex],
                    kvCache.Values[layerIndex],
                    effectivePosOffset,
                    (uint)kvCache.MaxSeqLen);

                // 2. Считаем внимание по всем накопленным в кэше токенам
                attnHeads = _nn.FlashAttention(
                    qRope,
                    kRope,
                    vHeads,
                    _isCausal,
                    kvCacheK: kvCache.Keys[layerIndex],
                    kvCacheV: kvCache.Values[layerIndex],
                    posOffset: effectivePosOffset,
                    maxCacheSeqLen: (uint)kvCache.MaxSeqLen,
                    layerId: $"{_layerId}.flash_kv");
            }
            else
            {
                attnHeads = _nn.FlashAttention(qRope, kRope, vHeads, _isCausal, layerId: $"{_layerId}.flash");
            }

            var attnPerm = _nn.Permute(attnHeads, new[] { 0, 2, 1, 3 }, shardedAxis: 1, $"{_layerId}.perm_out");
            var attn3D = attnPerm.View(new[] { batch, seqLen, _dModel });

            return Wo.Forward(attn3D);
        }


        public IEnumerable<Tensor> Parameters()
        {
            yield return Wq.Weight; yield return Wq.Bias;
            yield return Wk.Weight; yield return Wk.Bias;
            yield return Wv.Weight; yield return Wv.Bias;
            yield return Wo.Weight; yield return Wo.Bias;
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
