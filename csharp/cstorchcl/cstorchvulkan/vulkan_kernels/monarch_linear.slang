#if defined(USE_FP16)
typedef half scalar_t;
#else
typedef float scalar_t;
#endif

struct PushConsts {
    uint NumTokens;
    uint InFeatures;
    uint OutFeatures;
    uint Bin;        // b_in
    uint Nin;        // n_in  (Bin * Nin == InFeatures)
    uint Bout;       // b_out
    uint Nout;       // n_out (Bout * Nout == OutFeatures)
    uint HasBias;
};

[[vk::push_constant]] PushConsts pc;

[[vk::binding(0)]] StructuredBuffer<scalar_t> X;           // [NumTokens, InFeatures]
[[vk::binding(1)]] StructuredBuffer<scalar_t> WR;          // [Bin, Nin, Nout]
[[vk::binding(2)]] StructuredBuffer<scalar_t> WL;          // [Nout, Bin, Bout]
[[vk::binding(3)]] StructuredBuffer<scalar_t> Bias;        // [OutFeatures]
[[vk::binding(4)]] RWStructuredBuffer<scalar_t> Y;         // [NumTokens, OutFeatures]
[[vk::binding(5)]] RWStructuredBuffer<float> MidBuf;       // [NumTokens, Bin, Nout]

// Backward буферы (без InterlockedAdd — частичные вклады по токенам сворачиваются через ReduceColumnsSum)
[[vk::binding(6)]] StructuredBuffer<scalar_t> GradOut;     // [NumTokens, OutFeatures]
[[vk::binding(7)]] RWStructuredBuffer<scalar_t> GradX;     // [NumTokens, InFeatures]
[[vk::binding(8)]] RWStructuredBuffer<scalar_t> GradWRPart;// [NumTokens, Bin * Nin * Nout]
[[vk::binding(9)]] RWStructuredBuffer<scalar_t> GradWLPart;// [NumTokens, Nout * Bin * Bout]

// 1. FORWARD: 1 поток = 1 выходной элемент (tok, outIdx)
[shader("compute")]
[numthreads(256, 1, 1)]
void monarch_forward(uint3 tid : SV_DispatchThreadID) {
    uint total = pc.NumTokens * pc.OutFeatures;
    if (tid.x >= total) return;

    uint outIdx = tid.x % pc.OutFeatures;
    uint tok = tid.x / pc.OutFeatures;

    uint nout = outIdx / pc.Bout;
    uint bout = outIdx % pc.Bout;

    uint xBase = tok * pc.InFeatures;
    uint midBase = (tok * pc.Bin) * pc.Nout;

    float accOut = (pc.HasBias == 1) ? float(Bias[outIdx]) : 0.0f;

    for (uint bin = 0; bin < pc.Bin; bin++) {
        float midVal = 0.0f;
        uint xRow = xBase + bin * pc.Nin;
        uint wrBase = (bin * pc.Nin) * pc.Nout + nout;

        for (uint nin = 0; nin < pc.Nin; nin++) {
            midVal += float(X[xRow + nin]) * float(WR[wrBase + nin * pc.Nout]);
        }

        if (bout == 0) {
            MidBuf[midBase + bin * pc.Nout + nout] = midVal;
        }

        accOut += midVal * float(WL[(nout * pc.Bin + bin) * pc.Bout + bout]);
    }

    Y[tid.x] = scalar_t(accOut);
}

// 2. BACKWARD ПО ВХОДУ X (GradX): 1 поток = 1 входной элемент (tok, inIdx)
[shader("compute")]
[numthreads(256, 1, 1)]
void monarch_backward_x(uint3 tid : SV_DispatchThreadID) {
    uint total = pc.NumTokens * pc.InFeatures;
    if (tid.x >= total) return;

    uint inIdx = tid.x % pc.InFeatures;
    uint tok = tid.x / pc.InFeatures;

    uint bin = inIdx / pc.Nin;
    uint nin = inIdx % pc.Nin;

    uint dyBase = tok * pc.OutFeatures;
    uint wrBase = (bin * pc.Nin + nin) * pc.Nout;
    float gradXAcc = 0.0f;

    for (uint nout = 0; nout < pc.Nout; nout++) {
        float dMid = 0.0f;
        uint wlRow = (nout * pc.Bin + bin) * pc.Bout;
        uint dyRow = dyBase + nout * pc.Bout;

        for (uint bout = 0; bout < pc.Bout; bout++) {
            dMid += float(GradOut[dyRow + bout]) * float(WL[wlRow + bout]);
        }

        gradXAcc += dMid * float(WR[wrBase + nout]);
    }

    GradX[tid.x] = scalar_t(gradXAcc);
}

// 3. BACKWARD ПО ВЕСАМ (частичные градиенты по токенам без атомиков): 1 поток = 1 (tok, bin, nout)
[shader("compute")]
[numthreads(256, 1, 1)]
void monarch_backward_weights(uint3 tid : SV_DispatchThreadID) {
    uint total = pc.NumTokens * pc.Bin * pc.Nout;
    if (tid.x >= total) return;

    uint nout = tid.x % pc.Nout;
    uint tmp = tid.x / pc.Nout;
    uint bin = tmp % pc.Bin;
    uint tok = tmp / pc.Bin;

    float midVal = MidBuf[(tok * pc.Bin + bin) * pc.Nout + nout];
    uint dyRow = tok * pc.OutFeatures + nout * pc.Bout;
    uint wlRow = (nout * pc.Bin + bin) * pc.Bout;
    uint wlPartBase = tok * (pc.Nout * pc.Bin * pc.Bout) + wlRow;

    float dMid = 0.0f;
    for (uint bout = 0; bout < pc.Bout; bout++) {
        float dy = float(GradOut[dyRow + bout]);
        GradWLPart[wlPartBase + bout] = scalar_t(midVal * dy);
        dMid += dy * float(WL[wlRow + bout]);
    }

    uint xRow = tok * pc.InFeatures + bin * pc.Nin;
    uint wrColOffset = (bin * pc.Nin) * pc.Nout + nout;
    uint wrPartBase = tok * (pc.Bin * pc.Nin * pc.Nout) + wrColOffset;

    for (uint nin = 0; nin < pc.Nin; nin++) {
        float xVal = float(X[xRow + nin]);
        GradWRPart[wrPartBase + nin * pc.Nout] = scalar_t(xVal * dMid);
    }
}


