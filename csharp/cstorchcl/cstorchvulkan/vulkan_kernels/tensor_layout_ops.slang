// tensor_layout_ops.slang
#ifdef USE_FP16
typedef half ScalarType;
#else
typedef float ScalarType;
#endif

// ============================================================================
// 1. УНИВЕРСАЛЬНЫЙ PERMUTE (до 4 измерений)
// ============================================================================
struct PermutePushConstants
{
    uint totalElements; // Число элементов в локальном шарде GPU
    uint rank;          // 2, 3 или 4
    uint shape0, shape1, shape2, shape3;
    uint outStride0, outStride1, outStride2, outStride3;
    uint perm0, perm1, perm2, perm3;
};

[vk::push_constant]
PermutePushConstants permPc;

[shader("compute")]
[numthreads(256, 1, 1)]
void tensor_permute(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<ScalarType> src,
    RWStructuredBuffer<ScalarType> dst)
{
    uint idx = tid.x;
    if (idx >= permPc.totalElements) return;

    uint inShape[4]   = { permPc.shape0, permPc.shape1, permPc.shape2, permPc.shape3 };
    uint outStride[4] = { permPc.outStride0, permPc.outStride1, permPc.outStride2, permPc.outStride3 };
    uint perm[4]      = { permPc.perm0, permPc.perm1, permPc.perm2, permPc.perm3 };

    // 1. Декодируем плоский индекс idx в координаты входного тензора
    uint coords[4] = { 0, 0, 0, 0 };
    uint rem = idx;
    for (int d = int(permPc.rank) - 1; d >= 0; d--)
    {
        coords[d] = rem % inShape[d];
        rem /= inShape[d];
    }

    // 2. Вычисляем плоский индекс в выходном тензоре с учетом перестановки осей
    uint outIdx = 0;
    for (uint d = 0; d < permPc.rank; d++)
    {
        outIdx += coords[perm[d]] * outStride[d];
    }

    dst[outIdx] = src[idx];
}

// ============================================================================
// 2. ROTARY POSITIONAL EMBEDDINGS (RoPE Forward и Backward)
// Ожидает локальную форму: [Batch, ShardHeads, SeqLen, HeadDim]
// ============================================================================
struct RopePushConstants
{
    uint totalPairs;    // (Batch * ShardHeads * SeqLen * HeadDim) / 2
    uint seqLen;
    uint halfHeadDim;   // HeadDim / 2
    uint posOffset;     // Смещение позиции (0 при обучении, cacheLen при инференсе)
    float thetaBase;    // Базовая частота (обычно 10000.0f или 500000.0f для Llama-3)
    uint isBackward;    // 0 = Forward (+theta), 1 = Backward (-theta)
};

[vk::push_constant]
RopePushConstants ropePc;

[shader("compute")]
[numthreads(256, 1, 1)]
void rope_apply(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<ScalarType> xIn,
    RWStructuredBuffer<ScalarType> xOut)
{
    uint pairIdx = tid.x;
    if (pairIdx >= ropePc.totalPairs) return;

    // Восстанавливаем координаты пары (d in 0..halfHeadDim-1, pos in 0..seqLen-1)
    uint d = pairIdx % ropePc.halfHeadDim;
    uint row = pairIdx / ropePc.halfHeadDim;
    uint pos = (row % ropePc.seqLen) + ropePc.posOffset;

    // Вычисляем угол вращения в FP32 для максимальной точности
    float exponent = -float(2 * d) / float(ropePc.halfHeadDim * 2);
    float freq = pow(ropePc.thetaBase, exponent);
    float angle = float(pos) * freq;

    float cosVal = cos(angle);
    float sinVal = sin(angle);
    if (ropePc.isBackward == 1)
    {
        sinVal = -sinVal; // Транспонированная матрица поворота R^T для Backward
    }

    // Стандартная раскладка NeoX / Llama: первая половина [d] и вторая половина [d + halfHeadDim]
    uint baseOffset = row * (ropePc.halfHeadDim * 2);
    float x0 = float(xIn[baseOffset + d]);
    float x1 = float(xIn[baseOffset + d + ropePc.halfHeadDim]);

    float out0 = x0 * cosVal - x1 * sinVal;
    float out1 = x0 * sinVal + x1 * cosVal;

    xOut[baseOffset + d] = ScalarType(out0);
    xOut[baseOffset + d + ropePc.halfHeadDim] = ScalarType(out1);
}
