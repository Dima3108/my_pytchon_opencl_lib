using System;
using cstorchvk.compiler;
using cstorchvk.core;

namespace cstorchvk.autograd
{
    // ========================================================================
    // 1. LinearOp
    // ========================================================================
    public class LinearOp : Op
    {
        private readonly string _layerId;

        public LinearOp(Tensor x, Tensor w, Tensor bias, Tensor output, NnVkGlob engine, string layerId)
        {
            Inputs = new[] { x, w, bias };
            Output = output;
            Engine = engine ?? throw new ArgumentNullException(nameof(engine));
            _layerId = layerId;
        }

        public override Tensor[] Backward(Tensor gradOutput)
        {
            if (gradOutput == null) throw new ArgumentNullException(nameof(gradOutput));

            var (gradX, gradW, gradBias) = Engine.LinearBackward(
                gradOutput,
                Inputs[0], // x
                Inputs[1], // w
                Inputs[2], // bias
                _layerId);

            return new Tensor[] { gradX!, gradW!, gradBias! };
        }
    }

    // ========================================================================
    // 2. RMSNormOp
    // ========================================================================
    public class RMSNormOp : Op
    {
        private readonly VirtualBuffer _invRmsCache;
        private readonly string _layerId;

        public RMSNormOp(Tensor x, Tensor gamma, Tensor output, VirtualBuffer invRmsCache, NnVkGlob engine, string layerId)
        {
            Inputs = new[] { x, gamma };
            Output = output;
            _invRmsCache = invRmsCache ?? throw new ArgumentNullException(nameof(invRmsCache));
            Engine = engine ?? throw new ArgumentNullException(nameof(engine));
            _layerId = layerId;
        }

        public override Tensor[] Backward(Tensor gradOutput)
        {
            if (gradOutput == null) throw new ArgumentNullException(nameof(gradOutput));

            var (gradX, gradGamma) = Engine.RmsNormBackward(
                gradOutput,
                Inputs[0], // x
                Inputs[1], // gamma
                _invRmsCache,
                _layerId);

            return new Tensor[] { gradX, gradGamma };
        }
    }

    // ========================================================================
    // 3. SoftmaxOp
    // ========================================================================
    public class SoftmaxOp : Op
    {
        private readonly string _layerId;

        public SoftmaxOp(Tensor x, Tensor y, NnVkGlob engine, string layerId = "softmax")
        {
            Inputs = new[] { x };
            Output = y;
            Engine = engine ?? throw new ArgumentNullException(nameof(engine));
            _layerId = layerId;
        }

        public override Tensor[] Backward(Tensor gradOutput)
        {
            if (gradOutput == null) throw new ArgumentNullException(nameof(gradOutput));

            // Передаем Output (вероятности Y прямого прохода) для экономии памяти
            Tensor gradInput = Engine.SoftmaxBackward(gradOutput, Output, _layerId);
            return new Tensor[] { gradInput };
        }
    }
}


namespace cstorchvk.autograd
{
    public class ActivationOp : Op
    {
        private readonly ActivationOpType _opType;
        private readonly float _alpha;
        private readonly string _opId;

        public ActivationOp(
            Tensor x,
            Tensor y,
            ActivationOpType opType,
            float alpha,
            NnVkGlob engine,
            string opId = "act")
        {
            Inputs = new[] { x };
            Output = y;
            _opType = opType;
            _alpha = alpha;
            Engine = engine ?? throw new ArgumentNullException(nameof(engine));
            _opId = opId;
        }

        public override Tensor[] Backward(Tensor gradOutput)
        {
            if (gradOutput == null) throw new ArgumentNullException(nameof(gradOutput));

            // В нашей библиотеке производные считаются по исходному входу x (Inputs)
            Tensor gradInput = Engine.RunActivationBackward(
                Inputs[0],
                gradOutput,
                _opType,
                _alpha,
                _opId);

            return new Tensor[] { gradInput };
        }
    }
    public class MseLossOp : Op
    {
        private readonly string _layerId;

        public MseLossOp(Tensor pred, Tensor target, Tensor loss, NnVkGlob engine, string layerId = "mse")
        {
            Inputs = new[] { pred, target };
            Output = loss;
            Engine = engine ?? throw new ArgumentNullException(nameof(engine));
            _layerId = layerId;
        }

        public override Tensor[] Backward(Tensor gradOutput)
        {
            // Вычисляем градиент только по pred (Inputs); для target (Inputs) возвращаем null
            Tensor gradPred = Engine.MseLossBackward(Inputs[0], Inputs[0], _layerId);
            return new Tensor[] { gradPred, null! };
        }
    }
    public class PermuteOp : Op
    {
        private readonly int[] _invDims;
        private readonly int _outShardAxis;
        private readonly string _layerId;

        public PermuteOp(Tensor x, Tensor y, int[] dims, int inShardAxis, int outShardAxis, NnVkGlob engine, string layerId)
        {
            Inputs = new[] { x };
            Output = y;
            Engine = engine;
            _outShardAxis = outShardAxis;
            _layerId = layerId;

            // Обратная перестановка для Backward
            _invDims = new int[dims.Length];
            for (int i = 0; i < dims.Length; i++)
            {
                _invDims[dims[i]] = i;
            }
        }

        public override Tensor[] Backward(Tensor gradOutput)
        {
            Tensor gradInput = Engine.Permute(gradOutput, _invDims, _outShardAxis, $"{_layerId}_bwd");
            return new Tensor[] { gradInput };
        }
    }

    public class RopeOp : Op
    {
        private readonly uint _posOffset;
        private readonly float _thetaBase;
        private readonly string _layerId;

        public RopeOp(Tensor x, Tensor y, uint posOffset, float thetaBase, NnVkGlob engine, string layerId)
        {
            Inputs = new[] { x };
            Output = y;
            _posOffset = posOffset;
            _thetaBase = thetaBase;
            Engine = engine;
            _layerId = layerId;
        }

        public override Tensor[] Backward(Tensor gradOutput)
        {
            // Обратный проход RoPE — это поворот на угол (-theta)
            Tensor gradInput = Engine.ApplyRoPE(gradOutput, _posOffset, _thetaBase, isBackward: true, $"{_layerId}_bwd");
            return new Tensor[] { gradInput };
        }
    }
    public class FlashAttentionOp : Op
    {
        private readonly VirtualBuffer _lseBuf;
        private readonly bool _isCausal;
        private readonly string _layerId;

        public FlashAttentionOp(
            Tensor q, Tensor k, Tensor v, Tensor output,
            VirtualBuffer lseBuf, bool isCausal, NnVkGlob engine, string layerId)
        {
            Inputs = new[] { q, k, v };
            Output = output;
            _lseBuf = lseBuf;
            _isCausal = isCausal;
            Engine = engine;
            _layerId = layerId;
        }

        public override Tensor[] Backward(Tensor gradOutput)
        {
            var (dQ, dK, dV) = Engine.FlashAttentionBackward(
                gradOutput, Inputs[0], Inputs[1], Inputs[2], Output, _lseBuf, _isCausal, _layerId);
            return new[] { dQ, dK, dV };
        }
    }
    public class AddOp : Op
    {
        public AddOp(Tensor a, Tensor b, Tensor y, NnVkGlob engine)
        {
            Inputs = new[] { a, b };
            Output = y;
            Engine = engine;
        }

        public override Tensor[] Backward(Tensor gradOutput)
        {
            // Производная суммы (a + b) по обоим аргументам равна 1 * gradOutput
            return new[] { gradOutput, gradOutput };
        }
    }

    public class MulOp : Op
    {
        private readonly string _opId;

        public MulOp(Tensor a, Tensor b, Tensor y, NnVkGlob engine, string opId)
        {
            Inputs = new[] { a, b };
            Output = y;
            Engine = engine;
            _opId = opId;
        }

        public override Tensor[] Backward(Tensor gradOutput)
        {
            var (gradA, gradB) = Engine.MulBackward(Inputs.First(), Inputs.Last(), gradOutput, _opId);
            return new[] { gradA, gradB };
        }
    }


}
namespace cstorchvk.nn
{
    public class Embedding : IDisposable
    {
        private readonly VirtualDevice _device;
        private readonly NnVkGlob _nn;
        private readonly string _layerId;

        public Tensor Weight { get; }

        public Embedding(VirtualDevice device, NnVkGlob nn, int vocabSize, int dModel, string layerId = "emb")
        {
            _device = device;
            _nn = nn;
            _layerId = layerId;

            Weight = new Tensor(new[] { vocabSize, dModel }, device, $"{layerId}.Weight", requiresGrad: true);

            var rand = new Random(42);
            float[] hostWeights = new float[Weight.Size];
            for (int i = 0; i < hostWeights.Length; i++)
                hostWeights[i] = (float)(rand.NextDouble() * 0.04 - 0.02); // N(0, 0.02) как в GPT/LLaMA

            HostSender.ToDevice(hostWeights, Weight);
        }

        public Tensor Forward(int[] tokenIds, int[] batchSeqShape)
            => _nn.EmbeddingForward(tokenIds, batchSeqShape, Weight, _layerId);

        public void Dispose() => Weight.Dispose();
    }
}

namespace cstorchvk.autograd
{
    public class EmbeddingOp : Op
    {
        private readonly VirtualBuffer _tokenBuf;
        private readonly uint _totalTokens;
        private readonly string _layerId;

        public EmbeddingOp(VirtualBuffer tokenBuf, Tensor weightTable, Tensor output, uint totalTokens, NnVkGlob engine, string layerId)
        {
            _tokenBuf = tokenBuf;
            Inputs = new[] { weightTable };
            Output = output;
            _totalTokens = totalTokens;
            Engine = engine;
            _layerId = layerId;
        }

        public override Tensor[] Backward(Tensor gradOutput)
        {
            Tensor gradW = Engine.EmbeddingBackward(_tokenBuf, Inputs.First(), gradOutput, _totalTokens, _layerId);
            return new[] { gradW };
        }
    }

    public class CrossEntropyOp : Op
    {
        private readonly Tensor _precomputedGradLogits;

        public CrossEntropyOp(Tensor logits, Tensor precomputedGradLogits, Tensor loss, NnVkGlob engine)
        {
            Inputs = new[] { logits };
            _precomputedGradLogits = precomputedGradLogits;
            Output = loss;
            Engine = engine;
        }

        public override Tensor[] Backward(Tensor gradOutput)
        {
            // Градиент dLogits уже посчитан в Stage 2 шейдера cross_entropy_tp
            return new[] { _precomputedGradLogits };
        }
    }
}
public class ReshapeOp : Op
{
    public ReshapeOp(Tensor input, Tensor output)
    {
        Inputs = new[] { input };
        Output = output;
        // Engine не нужен, так как изменение формы не запускает шейдеры
    }

    public override Tensor[] Backward(Tensor gradOutput)
    {
        // На обратном проходе просто возвращаем градиенту исходную форму входного тензора
        Tensor gradInput = new Tensor(Inputs.First().Shape, gradOutput.Device, gradOutput.TensorID, requiresGrad: false);
        Array.Copy(gradOutput.DataBuffer.ShardElementCounts, gradInput.DataBuffer.ShardElementCounts, gradOutput.Device.DeviceCount);
        Array.Copy(gradOutput.DataBuffer.ShardSizesBytes, gradInput.DataBuffer.ShardSizesBytes, gradOutput.Device.DeviceCount);
        return new Tensor[] { gradInput };
    }
}


namespace cstorchvk.autograd
{
    public class TokenShiftOp : Op
    {
        private readonly string _layerId;

        public TokenShiftOp(Tensor x, Tensor mu, Tensor output, NnVkGlob engine, string layerId)
        {
            Inputs = new[] { x, mu };
            Output = output;
            Engine = engine ?? throw new ArgumentNullException(nameof(engine));
            _layerId = layerId;
        }

        public override Tensor[] Backward(Tensor gradOutput)
        {
            if (gradOutput == null) throw new ArgumentNullException(nameof(gradOutput));

            var (gradX, gradMu) = Engine.TokenShiftBackward(
                gradOutput,
                Inputs.First(), // x
                Inputs.Last(),  // mu
                _layerId);

            return new[] { gradX, gradMu };
        }
    }

    public class Wkv5Op : Op
    {
        private readonly string _layerId;

        public Wkv5Op(
            Tensor r,
            Tensor k,
            Tensor v,
            Tensor wDecay,
            Tensor uBonus,
            Tensor output,
            NnVkGlob engine,
            string layerId)
        {
            Inputs = new[] { r, k, v, wDecay, uBonus };
            Output = output;
            Engine = engine ?? throw new ArgumentNullException(nameof(engine));
            _layerId = layerId;
        }

        public override Tensor[] Backward(Tensor gradOutput)
        {
            if (gradOutput == null) throw new ArgumentNullException(nameof(gradOutput));

            var (dR, dK, dV, dW, dU) = Engine.Wkv5Backward(
                gradOutput,
                Inputs.First(),          // r
                Inputs.Skip(1).First(),  // k
                Inputs.Skip(2).First(),  // v
                Inputs.Skip(3).First(),  // wDecay
                Inputs.Last(),           // uBonus
                _layerId);

            return new[] { dR, dK, dV, dW, dU };
        }
    }
}

namespace cstorchvk.autograd
{
    public class ScaledEmbeddingOp : Op
    {
        private readonly VirtualBuffer _tokenBuf;
        private readonly uint _totalTokens;
        private readonly float _scale;
        private readonly string _layerId;

        public ScaledEmbeddingOp(VirtualBuffer tokenBuf, Tensor weightTable, Tensor output, uint totalTokens, float scale, NnVkGlob engine, string layerId)
        {
            _tokenBuf = tokenBuf;
            Inputs = new[] { weightTable };
            Output = output;
            _totalTokens = totalTokens;
            _scale = scale;
            Engine = engine;
            _layerId = layerId;
        }

        public override Tensor[] Backward(Tensor gradOutput)
        {
            Tensor gradW = Engine.ScaledEmbeddingBackward(_tokenBuf, Inputs.First(), gradOutput, _totalTokens, _scale, _layerId);
            return new[] { gradW };
        }
    }
}
namespace cstorchvk.autograd
{
    public class SoftCapOp : Op
    {
        private readonly float _cap;
        private readonly string _layerId;

        public SoftCapOp(Tensor x, Tensor y, float cap, NnVkGlob engine, string layerId)
        {
            Inputs = new[] { x };
            Output = y;
            _cap = cap;
            Engine = engine;
            _layerId = layerId;
        }

        public override Tensor[] Backward(Tensor gradOutput)
        {
            Tensor gradIn = Engine.LogitSoftCapBackward(Inputs.First(), gradOutput, _cap, _layerId);
            return new[] { gradIn };
        }
    }

    public class TiedLinearOp : Op
    {
        private readonly string _layerId;

        public TiedLinearOp(Tensor x, Tensor embWeight, Tensor y, NnVkGlob engine, string layerId)
        {
            Inputs = new[] { x, embWeight };
            Output = y;
            Engine = engine;
            _layerId = layerId;
        }

        public override Tensor[] Backward(Tensor gradOutput)
        {
            var (gradX, gradEmbW) = Engine.TiedLinearBackward(gradOutput, Inputs.First(), Inputs.Last(), _layerId);
            return new Tensor[] { gradX!, gradEmbW! };
        }
    }
}
namespace cstorchvk.autograd
{
    public class LinearMemoryOp : Op
    {
        private readonly VirtualBuffer _initialStateBuf;
        private readonly VirtualBuffer _stateHistory;
        private readonly uint _dState;
        private readonly bool _hasPrevState;
        private readonly string _layerId;

        public LinearMemoryOp(
            Tensor x,
            Tensor gatesFull,
            Tensor readerC,
            Tensor output,
            VirtualBuffer initialStateBuf,
            VirtualBuffer stateHistory,
            uint dState,
            bool hasPrevState,
            NnVkGlob engine,
            string layerId)
        {
            Inputs = new[] { x, gatesFull, readerC };
            Output = output;
            _initialStateBuf = initialStateBuf;
            _stateHistory = stateHistory;
            _dState = dState;
            _hasPrevState = hasPrevState;
            Engine = engine ?? throw new ArgumentNullException(nameof(engine));
            _layerId = layerId;
        }

        public override Tensor[] Backward(Tensor gradOutput)
        {
            if (gradOutput == null) throw new ArgumentNullException(nameof(gradOutput));

            var (gradX, gradGates, gradReader) = Engine.LinearMemoryBackward(
                gradOutput,
                Inputs[0], // x
                Inputs[1], // gatesFull
                Inputs[2], // readerC
                _initialStateBuf,
                _stateHistory,
                _dState,
                _hasPrevState,
                _layerId);

            return new[] { gradX, gradGates, gradReader };
        }
    }
}

public class AllGatherOp : Op
{
    private readonly uint _numRows;
    private readonly uint _totalCols;

    public AllGatherOp(Tensor shardedInput, Tensor fullOutput, uint numRows, uint totalCols, NnVkGlob engine)
    {
        Inputs = new[] { shardedInput };
        Output = fullOutput;
        _numRows = numRows;
        _totalCols = totalCols;
        Engine = engine;
    }

    public override Tensor[] Backward(Tensor gradOutput)
    {
        // Раскладываем и суммируем градиенты обратно по шардам исходного тензора
        var gradSharded = new Tensor(Inputs[0].Shape, gradOutput.Device, $"{Inputs[0].TensorID}_gather_grad", requiresGrad: false);
        Engine.AllReduceScatterColumns(gradOutput.DataBuffer, gradSharded.DataBuffer, _numRows, _totalCols);
        return new[] { gradSharded };
    }
}
namespace cstorchvk.autograd
{
    public class CausalConv1dOp : Op
    {
        private readonly string _layerId;

        public CausalConv1dOp(Tensor x, Tensor weight, Tensor bias, Tensor output, NnVkGlob engine, string layerId)
        {
            Inputs = new[] { x, weight, bias };
            Output = output;
            Engine = engine ?? throw new ArgumentNullException(nameof(engine));
            _layerId = layerId;
        }

        public override Tensor[] Backward(Tensor gradOutput)
        {
            if (gradOutput == null) throw new ArgumentNullException(nameof(gradOutput));

            var (gradX, gradW, gradB) = Engine.CausalConv1dBackward(
                gradOutput,
                Inputs[0], // x
                Inputs[1], // weight
                Inputs[2], // bias
                _layerId);

            return new Tensor[] { gradX!, gradW!, gradB! };
        }
    }
}
namespace cstorchvk.autograd
{
    public class DropoutOp : Op
    {
        private readonly VirtualBuffer _maskBuf;
        private readonly float _scale;
        private readonly string _opId;

        public DropoutOp(Tensor x, Tensor y, VirtualBuffer maskBuf, float scale, NnVkGlob engine, string opId)
        {
            Inputs = new[] { x };
            Output = y;
            _maskBuf = maskBuf;
            _scale = scale;
            Engine = engine ?? throw new ArgumentNullException(nameof(engine));
            _opId = opId;
        }

        public override Tensor[] Backward(Tensor gradOutput)
        {
            if (gradOutput == null) throw new ArgumentNullException(nameof(gradOutput));
            Tensor gradIn = Engine.DropoutBackward(gradOutput, _maskBuf, _scale, _opId);
            return new[] { gradIn };
        }
    }
}
public class ConcatSeqOp : Op
{
    private readonly string _opId;

    public ConcatSeqOp(Tensor visualTokens, Tensor textTokens, Tensor output, NnVkGlob engine, string opId)
    {
        Inputs = new[] { visualTokens, textTokens };
        Output = output;
        Engine = engine ?? throw new ArgumentNullException(nameof(engine));
        _opId = opId;
    }

    public override Tensor[] Backward(Tensor gradOutput)
    {
        var (gVis, gTxt) = Engine.ConcatTokensBackward(gradOutput, Inputs[0], Inputs[1], _opId);
        return new Tensor[] { gVis!, gTxt! };
    }
}
// В Operations.cs (namespace cstorchvk.autograd):
public class MonarchLinearOp : Op
{
    private readonly VirtualBuffer _midBuf;
    private readonly int _bIn, _nIn, _bOut, _nOut;
    private readonly string _layerId;

    public MonarchLinearOp(
        Tensor x, Tensor wR, Tensor wL, Tensor? bias, Tensor output,
        VirtualBuffer midBuf, int bIn, int nIn, int bOut, int nOut,
        NnVkGlob engine, string layerId)
    {
        Inputs = bias != null ? new[] { x, wR, wL, bias } : new[] { x, wR, wL };
        Output = output;
        _midBuf = midBuf;
        _bIn = bIn; _nIn = nIn; _bOut = bOut; _nOut = nOut;
        Engine = engine ?? throw new ArgumentNullException(nameof(engine));
        _layerId = layerId;
    }

    public override Tensor[] Backward(Tensor gradOutput)
    {
        Tensor? bias = Inputs.Length == 4 ? Inputs[3] : null;
        var (gX, gWR, gWL, gB) = Engine.MonarchLinearBackward(
            gradOutput, Inputs[0], Inputs[1], Inputs[2], bias,
            _midBuf, _bIn, _nIn, _bOut, _nOut, _layerId);

        return bias != null
            ? new Tensor[] { gX!, gWR!, gWL!, gB! }
            : new Tensor[] { gX!, gWR!, gWL! };
    }
}

public class BellFlashAttentionOp : Op
{
    private readonly VirtualBuffer _logSumExpBuf;
    private readonly float _scale;
    private readonly bool _isCausal;
    private readonly float _baseC;
    private readonly string _layerId;

    public BellFlashAttentionOp(
        Tensor q, Tensor k, Tensor v, Tensor output,
        VirtualBuffer logSumExpBuf, float scale, bool isCausal, float baseC,
        NnVkGlob engine, string layerId)
    {
        Inputs = new[] { q, k, v };
        Output = output;
        _logSumExpBuf = logSumExpBuf;
        _scale = scale;
        _isCausal = isCausal;
        _baseC = baseC;
        Engine = engine ?? throw new ArgumentNullException(nameof(engine));
        _layerId = layerId;
    }

    public override Tensor[] Backward(Tensor gradOutput)
    {
        var (dQ, dK, dV) = Engine.BellFlashAttentionBackward(
            gradOutput, Inputs[0], Inputs[1], Inputs[2], Output,
            _logSumExpBuf, _scale, _isCausal, _baseC, _layerId);
        return new Tensor[] { dQ!, dK!, dV! };
    }
}
public class RepeatBatchOp : Op
{
    private readonly int _batchSize;
    private readonly string _layerId;

    public RepeatBatchOp(Tensor input, Tensor output, int batchSize, NnVkGlob engine, string layerId)
    {
        Inputs = new[] { input };
        Output = output;
        _batchSize = batchSize;
        Engine = engine ?? throw new ArgumentNullException(nameof(engine));
        _layerId = layerId;
    }

    public override Tensor[] Backward(Tensor gradOutput)
    {
        var gradInput = Engine.RepeatBatchBackward(gradOutput, Inputs[0], _batchSize, _layerId);
        return new Tensor[] { gradInput };
    }
}

    public class BmmOp : Op
    {
        private readonly bool _transA;
        private readonly bool _transB;
        private readonly string _opId;

        public BmmOp(
            Tensor a, Tensor b, Tensor y,
            bool transA, bool transB,
            NnVkGlob engine, string opId)
        {
            Inputs = new[] { a, b };
            Output = y;
            Engine = engine;
            _transA = transA;
            _transB = transB;
            _opId = opId;
        }

        public override Tensor[] Backward(Tensor gradOutput)
        {
            Tensor a = Inputs[0];
            Tensor b = Inputs[1];

            Tensor? gradA = null;
            Tensor? gradB = null;

            // 1. Градиент по A
            if (a.RequiresGrad)
            {
                if (!_transA && !_transB)
                    gradA = Engine.BatchedMatMul(gradOutput, b, transA: false, transB: true,layerId: $"{_opId}_bwd_a");
                else if (!_transA && _transB)
                    gradA = Engine.BatchedMatMul(gradOutput, b, transA: false, transB: false,layerId: $"{_opId}_bwd_a");
                else if (_transA && !_transB)
                    gradA = Engine.BatchedMatMul(b, gradOutput, transA: false, transB: true,layerId: $"{_opId}_bwd_a");
                else
                    gradA = Engine.BatchedMatMul(b, gradOutput, transA: true, transB: true,layerId: $"{_opId}_bwd_a");

                // Если у A был batch == 1 (бродкастинг), сворачиваем батч в 1 матрицу
                if (a.Shape[0] == 1 && gradA.Shape[0] > 1)
                {
                    var reducedA = new Tensor(a.Shape, a.Device, $"{_opId}_reduce_a", requiresGrad: false);
                    Engine.ReduceColumnsSum(gradA.DataBuffer, reducedA.DataBuffer, (uint)gradA.Shape[0]);
                    gradA = reducedA;
                }
            }

            // 2. Градиент по B
            if (b.RequiresGrad)
            {
                if (!_transA && !_transB)
                    gradB = Engine.BatchedMatMul(a, gradOutput, transA: true, transB: false,layerId: $"{_opId}_bwd_b");
                else if (!_transA && _transB)
                    gradB = Engine.BatchedMatMul(gradOutput, a, transA: true, transB: false, layerId: $"{_opId}_bwd_b");
                else if (_transA && !_transB)
                    gradB = Engine.BatchedMatMul(a, gradOutput, transA: false, transB: false, layerId: $"{_opId}_bwd_b");
                else
                    gradB = Engine.BatchedMatMul(gradOutput, a, transA: true, transB: true, layerId: $"{_opId}_bwd_b");

                // Если у B был batch == 1 (бродкастинг), сворачиваем батч в 1 матрицу
                if (b.Shape[0] == 1 && gradB.Shape[0] > 1)
                {
                    var reducedB = new Tensor(b.Shape, b.Device, $"{_opId}_reduce_b", requiresGrad: false);
                    Engine.ReduceColumnsSum(gradB.DataBuffer, reducedB.DataBuffer, (uint)gradB.Shape[0]);
                    gradB = reducedB;
                }
            }

            return new Tensor[] { gradA!, gradB! };
        }
    }
namespace cstorchvk.autograd
{
    public class AddBiasOp : Op
    {
        private readonly string _opId;

        public AddBiasOp(Tensor x, Tensor bias, Tensor y, NnVkGlob engine, string opId)
        {
            Inputs = new[] { x, bias };
            Output = y;
            Engine = engine;
            _opId = opId;
        }

        public override Tensor[] Backward(Tensor gradOutput)
        {
            Tensor x = Inputs[0];
            Tensor bias = Inputs[1];

            Tensor? gradX = null;
            Tensor? gradBias = null;

            if (x.RequiresGrad)
            {
                gradX = new Tensor(x.Shape, x.Device, $"{_opId}_grad_x", requiresGrad: false);
                Array.Copy(gradOutput.DataBuffer.ShardElementCounts, gradX.DataBuffer.ShardElementCounts, x.Device.DeviceCount);
                Array.Copy(gradOutput.DataBuffer.ShardSizesBytes, gradX.DataBuffer.ShardSizesBytes, x.Device.DeviceCount);
                x.Device.CopyBuffer(gradOutput.DataBuffer, gradX.DataBuffer);
            }

            if (bias.RequiresGrad)
            {
                gradBias = new Tensor(bias.Shape, bias.Device, $"{_opId}_grad_bias", requiresGrad: false);
                uint totalRows = (uint)(x.Size / bias.Size);
                Engine.ReduceColumnsSum(gradOutput.DataBuffer, gradBias.DataBuffer, totalRows);
            }

            return new Tensor[] { gradX!, gradBias! };
        }
    }
}
namespace cstorchvk.autograd
{
    public class AllGatherColumnsOp : Op
    {
        public AllGatherColumnsOp(Tensor shardedX, Tensor fullX, NnVkGlob engine)
        {
            Inputs = new[] { shardedX };
            Output = fullX;
            Engine = engine;
        }

        public override Tensor[] Backward(Tensor partialFullGradX)
        {
            Tensor shardedX = Inputs[0];
            var gradX = new Tensor(shardedX.Shape, shardedX.Device, $"{shardedX.TensorID}_grad", requiresGrad: false);
            Array.Copy(shardedX.DataBuffer.ShardElementCounts, gradX.DataBuffer.ShardElementCounts, shardedX.Device.DeviceCount);
            Array.Copy(shardedX.DataBuffer.ShardSizesBytes, gradX.DataBuffer.ShardSizesBytes, shardedX.Device.DeviceCount);

            uint totalRows = (uint)(shardedX.Size / shardedX.Shape[^1]);
            uint totalCols = (uint)shardedX.Shape[^1];

            // Суммируем частичные градиенты со всех GPU и раскладываем по шардам X
            Engine.AllReduceScatterColumns(partialFullGradX.DataBuffer, gradX.DataBuffer, totalRows, totalCols);

            return new[] { gradX };
        }
    }
}

