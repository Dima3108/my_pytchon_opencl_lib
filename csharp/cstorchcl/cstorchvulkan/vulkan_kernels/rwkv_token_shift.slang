// rwkv_token_shift.slang
#ifdef USE_FP16
typedef half ScalarType;
#else
typedef float ScalarType;
#endif

struct PushConstants
{
    uint batch;
    uint seqLen;
    uint shardDim;      // Число столбцов на ЭТОМ GPU
    uint hasPrevState;  // 0 при обучении, 1 при пошаговой генерации (Decode)
};

[vk::push_constant]
PushConstants pc;

// Forward: out[b, t, c] = x[b, t, c] + mu[c] * (prev_x - x[b, t, c])
[shader("compute")]
[numthreads(256, 1, 1)]
void token_shift_forward(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<ScalarType> x,          // [Batch, SeqLen, shardDim]
    StructuredBuffer<ScalarType> mu,         // [shardDim]
    StructuredBuffer<ScalarType> prevStateX, // [Batch, shardDim]
    RWStructuredBuffer<ScalarType> outBuf)   // [Batch, SeqLen, shardDim]
{
    uint idx = tid.x;
    uint total = pc.batch * pc.seqLen * pc.shardDim;
    if (idx >= total) return;

    uint c = idx % pc.shardDim;
    uint tmp = idx / pc.shardDim;
    uint t = tmp % pc.seqLen;
    uint b = tmp / pc.seqLen;

    float curX = float(x[idx]);
    float prevX = 0.0f;

    if (t > 0)
        prevX = float(x[((b * pc.seqLen + (t - 1)) * pc.shardDim) + c]);
    else if (pc.hasPrevState == 1)
        prevX = float(prevStateX[b * pc.shardDim + c]);

    float m = float(mu[c]);
    outBuf[idx] = ScalarType(curX + m * (prevX - curX));
}

// Backward: считает gradX и частичный gradMuPart (потом суммируется через ReduceColumnsSum)
[shader("compute")]
[numthreads(256, 1, 1)]
void token_shift_backward(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<ScalarType> x,             // [Batch, SeqLen, shardDim]
    StructuredBuffer<ScalarType> mu,            // [shardDim]
    StructuredBuffer<ScalarType> gradOut,       // [Batch, SeqLen, shardDim]
    RWStructuredBuffer<ScalarType> gradX,       // [Batch, SeqLen, shardDim]
    RWStructuredBuffer<ScalarType> gradMuPart)  // [Batch * SeqLen, shardDim]
{
    uint idx = tid.x;
    uint total = pc.batch * pc.seqLen * pc.shardDim;
    if (idx >= total) return;

    uint c = idx % pc.shardDim;
    uint tmp = idx / pc.shardDim;
    uint t = tmp % pc.seqLen;
    uint b = tmp / pc.seqLen;

    float curX = float(x[idx]);
    float prevX = (t > 0) ? float(x[((b * pc.seqLen + (t - 1)) * pc.shardDim) + c]) : 0.0f;
    float gOut = float(gradOut[idx]);
    float m = float(mu[c]);

    // 1. Вклад в градиент по mu
    gradMuPart[idx] = ScalarType(gOut * (prevX - curX));

    // 2. Градиент по x[t]: от текущего шага (1 - mu) + от следующего шага (t + 1) с весом mu
    float gx = gOut * (1.0f - m);
    if (t + 1 < pc.seqLen)
    {
        float gNext = float(gradOut[((b * pc.seqLen + (t + 1)) * pc.shardDim) + c]);
        gx += gNext * m;
    }

    gradX[idx] = ScalarType(gx);
}
// Сохраняет последний токен последовательности x[b, seqLen - 1, c] в prevStateX[b, c]
[shader("compute")]
[numthreads(256, 1, 1)]
void token_shift_save_last(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<ScalarType> x,           // [Batch, SeqLen, shardDim]
    RWStructuredBuffer<ScalarType> prevStateX)// [Batch, shardDim]
{
    uint idx = tid.x;
    uint total = pc.batch * pc.shardDim;
    if (idx >= total) return;

    uint c = idx % pc.shardDim;
    uint b = idx / pc.shardDim;

    uint lastTokenOffset = ((b * pc.seqLen + (pc.seqLen - 1)) * pc.shardDim) + c;
    prevStateX[idx] = x[lastTokenOffset];
}
