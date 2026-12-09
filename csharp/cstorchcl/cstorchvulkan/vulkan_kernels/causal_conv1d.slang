#if defined(USE_FP16)
typedef half scalar_t;
#else
typedef float scalar_t;
#endif

struct PushConsts {
    uint Batch;
    uint SeqLen;
    uint ShardDim;
    uint KernelSize;
};

[[vk::push_constant]] PushConsts pc;

[[vk::binding(0)]] StructuredBuffer<scalar_t> X;           // [Batch, SeqLen, ShardDim]
[[vk::binding(1)]] StructuredBuffer<scalar_t> Weight;      // [ShardDim, KernelSize]
[[vk::binding(2)]] StructuredBuffer<scalar_t> Bias;        // [ShardDim]
[[vk::binding(3)]] RWStructuredBuffer<scalar_t> Out;       // [Batch, SeqLen, ShardDim]

// Backward буферы
[[vk::binding(4)]] StructuredBuffer<scalar_t> GradOut;     // [Batch, SeqLen, ShardDim]
[[vk::binding(5)]] RWStructuredBuffer<scalar_t> GradX;     // [Batch, SeqLen, ShardDim]
[[vk::binding(6)]] RWStructuredBuffer<scalar_t> GradWPart;    // [Batch * SeqLen, ShardDim * KernelSize] (для ReduceColumnsSum)

[shader("compute")]
[numthreads(256, 1, 1)]
void conv1d_forward(uint3 tid : SV_DispatchThreadID) {
    uint total = pc.Batch * pc.SeqLen * pc.ShardDim;
    if (tid.x >= total) return;

    uint d = tid.x % pc.ShardDim;
    uint tmp = tid.x / pc.ShardDim;
    uint t = tmp % pc.SeqLen;
    uint b = tmp / pc.SeqLen;

    scalar_t acc = Bias[d];
    uint wBase = d * pc.KernelSize;

    for (uint k = 0; k < pc.KernelSize; k++) {
        int srcT = int(t) - int(pc.KernelSize - 1 - k);
        if (srcT >= 0) {
            uint xIdx = ((b * pc.SeqLen + uint(srcT)) * pc.ShardDim) + d;
            acc += X[xIdx] * Weight[wBase + k];
        }
    }

    Out[tid.x] = acc;
}


[shader("compute")]
[numthreads(256, 1, 1)]
void conv1d_backward(uint3 tid : SV_DispatchThreadID) {
    uint total = pc.Batch * pc.SeqLen * pc.ShardDim;
    if (tid.x >= total) return;

    uint d = tid.x % pc.ShardDim;
    uint tmp = tid.x / pc.ShardDim;
    uint t = tmp % pc.SeqLen;
    uint b = tmp / pc.SeqLen;

    uint row = b * pc.SeqLen + t;
    uint wBase = d * pc.KernelSize;

    float xVal = float(X[tid.x]);
    float dyCurr = float(GradOut[tid.x]);
    float dxAcc = 0.0f;

    for (uint k = 0; k < pc.KernelSize; k++) {
        // 1. Вклад в GradX[b, t, d] от будущих шагов dstT = t + (KernelSize - 1 - k)
        uint dstT = t + (pc.KernelSize - 1 - k);
        if (dstT < pc.SeqLen) {
            uint dyIdx = ((b * pc.SeqLen + dstT) * pc.ShardDim) + d;
            dxAcc += float(GradOut[dyIdx]) * float(Weight[wBase + k]);
        }

        // 2. Вклад текущего шага t в GradWeight[d, k]
        int srcT = int(t) - int(pc.KernelSize - 1 - k);
        float srcVal = (srcT >= 0) ? float(X[((b * pc.SeqLen + uint(srcT)) * pc.ShardDim) + d]) : 0.0f;
        GradWPart[row * (pc.ShardDim * pc.KernelSize) + (wBase + k)] =scalar_t( dyCurr * srcVal);
    }

    GradX[tid.x] = scalar_t(dxAcc);
}
