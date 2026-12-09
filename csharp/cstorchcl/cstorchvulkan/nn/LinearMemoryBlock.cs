using cstorchvk.compiler;
using cstorchvk.core;
using cstorchvk.nn;
using System;
using System.Collections.Generic;
using System.Text;

namespace cstorchvulkan.nn
{
    public class LinearMemoryBlock : IDisposable
    {
        private readonly VirtualDevice _device;
        private readonly NnVkGlob _nn;
        private readonly uint _dState;
        private readonly string _layerId;

        public Linear GateProj { get; }   // [dModel -> 2 * dState]
        public Linear ReaderProj { get; } // [dModel -> dModel]
        public Linear OutProj { get; }    // [dModel -> dModel]

        public LinearMemoryBlock(VirtualDevice device, NnVkGlob nn, int dModel, int dState = 8, string layerId = "ssm")
        {
            _device = device;
            _nn = nn;
            _dState = (uint)dState;
            _layerId = layerId;

            GateProj = new Linear(device, nn, dModel, dState * 2, $"{layerId}.gate_proj");
            ReaderProj = new Linear(device, nn, dModel, dModel, $"{layerId}.reader_proj");
            OutProj = new Linear(device, nn, dModel, dModel, $"{layerId}.out_proj");
        }
        static bool HasNaN(Tensor t) => HostReturner.ToCpu(t).Any(v => float.IsNaN(v) || float.IsInfinity(v));
        public Tensor Forward(Tensor x, ref VirtualBuffer? memoryState)
        {
            uint batch = (uint)x.Shape[0];
            uint seqLen = (uint)x.Shape[1];
            uint dModel = (uint)x.Shape[2];

            bool hasPrevState = memoryState != null;
            if (memoryState == null)
            {
                // Инициализируем буфер состояния [Batch, TotalDModel, DState]
                memoryState = _device.CreateUniverseBuffer(
                    $"{_layerId}_state", (long)batch * dModel * _dState, sizeof(float), MemoryAccess.DeviceOnly);
                for (int i = 0; i < _device.DeviceCount; i++)
                {
                    long shardDim = x.DataBuffer.ShardElementCounts[i] / (batch * seqLen);
                    memoryState.ShardElementCounts[i] = batch * shardDim * _dState;
                    memoryState.ShardSizesBytes[i] = memoryState.ShardElementCounts[i] * sizeof(float);
                }
                _device.FillZero(memoryState);
            }

            // 1. Считаем все проекции за один вызов матричного умножения (без цикла по SeqLen!)
            var gatesSharded = GateProj.Forward(x);

            var readerC = ReaderProj.Forward(x);
            //Console.WriteLine($"gatesShared is nan={HasNaN(gatesSharded)},readerC is nan={HasNaN(readerC)}");
            // 2. Собираем полные гейты [Batch, SeqLen, 2 * dState] на каждый GPU (для 1 GPU — zero-copy)
            // 2. Собираем полные гейты [Batch, SeqLen, 2 * dState] на каждый GPU
            Tensor gatesFull;
            if (_device.DeviceCount == 1)
            {
                // На 1 GPU гейты уже полные и лежат в gatesSharded
                gatesFull = gatesSharded;
            }
            else
            {
                // AllGatherColumns создает буфер с именем $"{_layerId}.gather_gates_full"
                var fullGatesBuf = _nn.AllGatherColumns(
                    gatesSharded.DataBuffer, batch * seqLen, _dState * 2, $"{_layerId}.gather_gates");

                // Передаем ТОТ ЖЕ TensorID, чтобы Tensor подхватил fullGatesBuf из кэша VirtualDevice!
                gatesFull = new Tensor(
                    gatesSharded.Shape, _device, $"{_layerId}.gather_gates_full", gatesSharded.RequiresGrad);

                // Обновляем метаданные шардов (на каждом GPU теперь лежат все столбцы)
                for (int i = 0; i < _device.DeviceCount; i++)
                {
                    gatesFull.DataBuffer.ShardElementCounts[i] = gatesSharded.Size;
                    gatesFull.DataBuffer.ShardSizesBytes[i] = fullGatesBuf.ShardSizesBytes[i];
                }

                if (gatesFull.RequiresGrad)
                {
                    gatesFull.Creator = new AllGatherOp(gatesSharded, gatesFull, batch * seqLen, _dState * 2, _nn);
                }
            }
            //Console.WriteLine($"gatesFull is nan={HasNaN(gatesFull)}");

            // 3. Монолитный рекуррентный проход по всей последовательности за 1 dispatch
            var ssmOut = _nn.LinearMemoryForward(x, gatesFull, readerC, memoryState, _dState, hasPrevState, _layerId+".ssmOut");

            // 4. Выходная проекция
            return OutProj.Forward(ssmOut);
        }

        public void Dispose()
        {
            GateProj.Dispose();
            ReaderProj.Dispose();
            OutProj.Dispose();
        }
        public IEnumerable<Tensor> Parameters()
        {
            yield return GateProj.Bias;
            yield return GateProj.Weight;
            yield return ReaderProj.Bias;
            yield return ReaderProj.Weight;
            yield return OutProj.Bias;
            yield return OutProj.Weight;
        }
    }

}
