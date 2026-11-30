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

        public Tensor Forward(Tensor x, uint posOffset = 0)
        {
            int batch = x.Shape.First();
            int seqLen = x.Shape.Skip(1).First();

            // 1. Линейные проекции Q, K, V: [Batch, SeqLen, dModel] (шардированы по головам!)
            var qProj = Wq.Forward(x);
            var kProj = Wk.Forward(x);
            var vProj = Wv.Forward(x);

            // 2. Разбиваем последнюю ось на [Heads, HeadDim] (метаданные без копирования)
            var q4D = qProj.View(new[] { batch, seqLen, _numHeads, _headDim });
            var k4D = kProj.View(new[] { batch, seqLen, _numHeads, _headDim });
            var v4D = vProj.View(new[] { batch, seqLen, _numHeads, _headDim });

            // 3. Переставляем оси -> [Batch, Heads, SeqLen, HeadDim]
            var qHeads = _nn.Permute(q4D, new[] { 0, 2, 1, 3 }, shardedAxis: 2, $"{_layerId}.perm_q");
            var kHeads = _nn.Permute(k4D, new[] { 0, 2, 1, 3 }, shardedAxis: 2, $"{_layerId}.perm_k");
            var vHeads = _nn.Permute(v4D, new[] { 0, 2, 1, 3 }, shardedAxis: 2, $"{_layerId}.perm_v");


            // 4. Применяем RoPE к Q и K (локально на каждом GPU)
            var qRope = _nn.ApplyRoPE(qHeads, posOffset, _ropeTheta, isBackward: false, $"{_layerId}.rope_q");
            var kRope = _nn.ApplyRoPE(kHeads, posOffset, _ropeTheta, isBackward: false, $"{_layerId}.rope_k");

            // 5. Тайловый FlashAttention (локально на каждом GPU без межкартового обмена)
            var attnHeads = _nn.FlashAttention(qRope, kRope, vHeads, _isCausal,layerId: $"{_layerId}.flash");

            // 6. Возвращаем оси в [Batch, SeqLen, Heads, HeadDim] -> ReShape в [Batch, SeqLen, dModel]
            var attnPerm = _nn.Permute(attnHeads, new[] { 0, 2, 1, 3 }, shardedAxis: 1, $"{_layerId}.perm_out");
            var attn3D = attnPerm.View(new[] { batch, seqLen, _dModel });

            // 7. Финальная выходная проекция Wo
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
