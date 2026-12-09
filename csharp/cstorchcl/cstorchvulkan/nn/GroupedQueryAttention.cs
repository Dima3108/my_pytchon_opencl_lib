using cstorchvk.compiler;
using cstorchvk.core;

namespace cstorchvk.nn
{
    public class GroupedQueryAttention : IDisposable
    {
        private readonly VirtualDevice _device;
        private readonly NnVkGlob _nn;
        private readonly int _dModel;
        private readonly int _numHeads;
        private readonly int _numKvHeads;
        private readonly int _headDim;
        private readonly bool _isCausal;
        private readonly float _ropeTheta;
        private readonly float _softCap;
        private readonly string _layerId;

        public Linear Wq { get; }
        public Linear Wk { get; }
        public Linear Wv { get; }
        public Linear Wo { get; }

        public GroupedQueryAttention(
            VirtualDevice device,
            NnVkGlob nn,
            int dModel,
            int numHeads,
            int numKvHeads,
            int headDim = -1,
            bool isCausal = true,
            float ropeTheta = 10000.0f,
            float softCap = 0.0f,
            string layerId = "gqa")
        {
            if (numHeads % numKvHeads != 0)
                throw new ArgumentException($"numHeads ({numHeads}) должен делиться на numKvHeads ({numKvHeads}).");
            if (numKvHeads % device.DeviceCount != 0)
                throw new ArgumentException($"numKvHeads ({numKvHeads}) должен делиться на число GPU ({device.DeviceCount}).");

            _device = device;
            _nn = nn;
            _dModel = dModel;
            _numHeads = numHeads;
            _numKvHeads = numKvHeads;
            _headDim = headDim > 0 ? headDim : (dModel / numHeads);
            _isCausal = isCausal;
            _ropeTheta = ropeTheta;
            _softCap = softCap;
            _layerId = layerId;

            int qProjDim = _numHeads * _headDim;
            int kvProjDim = _numKvHeads * _headDim;

            Wq = new Linear(device, nn, dModel, qProjDim, $"{layerId}.wq");
            Wk = new Linear(device, nn, dModel, kvProjDim, $"{layerId}.wk");
            Wv = new Linear(device, nn, dModel, kvProjDim, $"{layerId}.wv");
            Wo = new Linear(device, nn, qProjDim, dModel, $"{layerId}.wo");
        }

        public Tensor Forward(Tensor x, uint posOffset = 0, KVCache? kvCache = null, int layerIndex = 0)
        {
            int batch = x.Shape.First();
            int seqLen = x.Shape.Skip(1).First();
            uint effectivePosOffset = kvCache != null ? (uint)kvCache.CurrentSeqLen : posOffset;

            var qProj = Wq.Forward(x); // [Batch, SeqLen, numHeads * headDim]
            var kProj = Wk.Forward(x); // [Batch, SeqLen, numKvHeads * headDim]
            var vProj = Wv.Forward(x); // [Batch, SeqLen, numKvHeads * headDim]

            var q4D = qProj.View(new[] { batch, seqLen, _numHeads, _headDim });
            var k4D = kProj.View(new[] { batch, seqLen, _numKvHeads, _headDim });
            var v4D = vProj.View(new[] { batch, seqLen, _numKvHeads, _headDim });

            var qHeads = _nn.Permute(q4D, new[] { 0, 2, 1, 3 }, shardedAxis: 2, $"{_layerId}.perm_q");
            var kHeads = _nn.Permute(k4D, new[] { 0, 2, 1, 3 }, shardedAxis: 2, $"{_layerId}.perm_k");
            var vHeads = _nn.Permute(v4D, new[] { 0, 2, 1, 3 }, shardedAxis: 2, $"{_layerId}.perm_v");

            var qRope = _nn.ApplyRoPE(qHeads, effectivePosOffset, _ropeTheta, isBackward: false, $"{_layerId}.rope_q");
            var kRope = _nn.ApplyRoPE(kHeads, effectivePosOffset, _ropeTheta, isBackward: false, $"{_layerId}.rope_k");

            Tensor attnHeads;
            if (kvCache != null)
            {
                _nn.WriteKvCache(kRope, vHeads, kvCache.Keys[layerIndex], kvCache.Values[layerIndex], effectivePosOffset, (uint)kvCache.MaxSeqLen);
                attnHeads = _nn.FlashAttention(
                    qRope, kRope, vHeads, _isCausal,
                    kvCacheK: kvCache.Keys[layerIndex],
                    kvCacheV: kvCache.Values[layerIndex],
                    posOffset: effectivePosOffset,
                    maxCacheSeqLen: (uint)kvCache.MaxSeqLen,
                    softCap: _softCap,
                    layerId: $"{_layerId}.flash_kv");
            }
            else
            {
                attnHeads = _nn.FlashAttention(qRope, kRope, vHeads, _isCausal, softCap: _softCap, layerId: $"{_layerId}.flash");
            }

            var attnPerm = _nn.Permute(attnHeads, new[] { 0, 2, 1, 3 }, shardedAxis: 1, $"{_layerId}.perm_out");
            var attn3D = attnPerm.View(new[] { batch, seqLen, _numHeads * _headDim });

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
            Wq.Dispose(); Wk.Dispose(); Wv.Dispose(); Wo.Dispose();
        }
    }
}
