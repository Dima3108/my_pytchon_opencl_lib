#if defined(USE_FP16)
typedef half scalar_t;
#else
typedef float scalar_t;
#endif

struct PushConsts {
    uint NumRows;
    uint ShardVocab;
    uint VocabOffset;
    uint DeviceIndex;
    uint DeviceCount;
    uint ValidCount;
    uint Mode;
    float Alpha;
    float T;
};

[[vk::push_constant]] PushConsts pc;

[[vk::binding(0)]] StructuredBuffer<scalar_t> Logits;      // [NumRows, ShardVocab]
[[vk::binding(1)]] RWStructuredBuffer<float> Probs;     // [NumRows, ShardVocab]
[[vk::binding(2)]] StructuredBuffer<int> Targets;          // [NumRows]
[[vk::binding(3)]] RWStructuredBuffer<float> RowLosses;    // [NumRows]
[[vk::binding(4)]] RWStructuredBuffer<scalar_t> GradBuf;   // GradLogits или GradProbs
[[vk::binding(5)]] RWStructuredBuffer<float> SharedComm;   // [NumRows * DeviceCount * 4]

groupshared float sdata[256];

float reduceMax(float v, uint tid) {
    sdata[tid] = v;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] = max(sdata[tid], sdata[tid + s]);
        GroupMemoryBarrierWithGroupSync();
    }
    return sdata[0];
}

float reduceSum(float v, uint tid) {
    sdata[tid] = v;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    return sdata[0];
}

// Forward: NASoftmax + NLLLoss за 4 быстрых прохода
[shader("compute")]
[numthreads(256, 1, 1)]
void na_ce_forward(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint row = gid.x;
    if (row >= pc.NumRows) return;
    uint tid = gtid.x;

    uint rowBase = row * pc.ShardVocab;
    uint commBase = (row * pc.DeviceCount + pc.DeviceIndex) * 4;

    if (pc.Mode == 1) {
        float m = -1e38f;
        for (uint i = tid; i < pc.ShardVocab; i += 256) m = max(m, float(Logits[rowBase + i]));
        float res = reduceMax(m, tid);
        if (tid == 0) SharedComm[commBase + 0] = res;
        return;
    }

    float xMax = -1e38f;
    for (uint d = 0; d < pc.DeviceCount; d++) xMax = max(xMax, SharedComm[(row * pc.DeviceCount + d) * 4 + 0]);

    if (pc.Mode == 2) {
        float su = 0.0f;
        for (uint i = tid; i < pc.ShardVocab; i += 256) {
            float w = pc.Alpha - pow(pc.Alpha, float(Logits[rowBase + i]) - xMax);
            su += 1.0f / (1.0f + w);
        }
        float res = reduceSum(su, tid);
        if (tid == 0) SharedComm[commBase + 1] = res;
        return;
    }

    float sumU = 0.0f;
    for (uint d = 0; d < pc.DeviceCount; d++) sumU += SharedComm[(row * pc.DeviceCount + d) * 4 + 1];
    float maxV = (1.0f / pc.Alpha) / sumU;

    if (pc.Mode == 3) {
        float sz = 0.0f;
        for (uint i = tid; i < pc.ShardVocab; i += 256) {
            float w = pc.Alpha - pow(pc.Alpha,min( float(Logits[rowBase + i]) - xMax,0));
            float v = (1.0f / (1.0f + w)) / sumU;
            sz += exp(min((v - maxV),0) * pc.T) * (1.0f - v);
        }
        float res = reduceSum(sz, tid);
        if (tid == 0) SharedComm[commBase + 2] = res;
        return;
    }

    // Mode 4: Запись Probs и вычисление NLLLoss = -log(probs[target] + 1e-12)
    float sumZ = 0.0f;
    for (uint d = 0; d < pc.DeviceCount; d++) sumZ += SharedComm[(row * pc.DeviceCount + d) * 4 + 2];

    int target = Targets[row];
    if (tid == 0) {
        RowLosses[row] = 0.0f;
        SharedComm[commBase + 3] = 0.0f;
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint i = tid; i < pc.ShardVocab; i += 256) {
        float w = pc.Alpha - pow(pc.Alpha, min(float(Logits[rowBase + i]) - xMax, 0.0f));
        float v = (1.0f / (1.0f + w)) / sumU;
        float arg = min((v - maxV) * pc.T, 0.0f);
        float p = clamp((exp(arg) * (1.0f - v)) / max(sumZ, 1e-12f), 0.0f, 1.0f);
        Probs[rowBase + i] = p;

        if (int(pc.VocabOffset + i) == target && target >= 0) {
            SharedComm[commBase + 3] = -log(p + 1e-12f);
        }
    }

    GroupMemoryBarrierWithGroupSync();

    if (tid == 0) {
        float lossVal = 0.0f;
        for (uint d = 0; d < pc.DeviceCount; d++) lossVal += SharedComm[(row * pc.DeviceCount + d) * 4 + 3];
        RowLosses[row] = lossVal;
    }
}

// Backward: Точный градиент dLoss / dLogits (3 прохода с редукцией по строкам)
[shader("compute")]
[numthreads(256, 1, 1)]
void na_ce_backward(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint row = gid.x;
    if (row >= pc.NumRows) return;
    uint tid = gtid.x;

    uint rowBase = row * pc.ShardVocab;
    uint commBase = (row * pc.DeviceCount + pc.DeviceIndex) * 4;
    int target = Targets[row];

    if (target < 0 || pc.ValidCount == 0) {
        for (uint i = tid; i < pc.ShardVocab; i += 256) GradBuf[rowBase + i] = scalar_t(0.0f);
        return;
    }

    float xMax = -1e38f;
    float sumU = 0.0f;
    float sumZ = 0.0f;
    for (uint d = 0; d < pc.DeviceCount; d++) {
        xMax = max(xMax, SharedComm[(row * pc.DeviceCount + d) * 4 + 0]);
        sumU += SharedComm[(row * pc.DeviceCount + d) * 4 + 1];
        sumZ += SharedComm[(row * pc.DeviceCount + d) * 4 + 2];
    }
    float maxV = (1.0f / pc.Alpha) / sumU;
    float invValid = 1.0f / float(pc.ValidCount);

    // Mode 1: Находим p_target и считаем dL/dz_target
    if (pc.Mode == 1) {
        if (tid == 0) SharedComm[commBase + 3] = 0.0f;
        GroupMemoryBarrierWithGroupSync();
        for (uint i = tid; i < pc.ShardVocab; i += 256) {
            if (int(pc.VocabOffset + i) == target) {
                float p = float(Probs[rowBase + i]);
                SharedComm[commBase + 3] = -invValid / (p + 1e-12f); // dL / dp_target
            }
        }
        return;
    }

    float dL_dpTarget = 0.0f;
    for (uint d = 0; d < pc.DeviceCount; d++) dL_dpTarget += SharedComm[(row * pc.DeviceCount + d) * 4 + 3];

    // Mode 2: Считаем скалярное произведение dot_v = sum_j (dL/dv_j * v_j) для редукции через sumU
    if (pc.Mode == 2) {
        float localDotV = 0.0f;
        for (uint i = tid; i < pc.ShardVocab; i += 256) {
            float w = pc.Alpha - pow(pc.Alpha, float(Logits[rowBase + i]) - xMax);
            float v = (1.0f / (1.0f + w)) / sumU;
            float p = float(Probs[rowBase + i]);
            float isTgt = (int(pc.VocabOffset + i) == target) ? 1.0f : 0.0f;

            // dL/dz_j = dL_dpTarget * (isTgt - p) / sumZ
            float dL_dz = dL_dpTarget * (isTgt - p) / sumZ;
            // dz_j/dv_j = z_j * (T - 1 / (1 - v_j))
            float z = p * sumZ;
            float dz_dv = z * (pc.T - 1.0f / max(1.0f - v, 1e-7f));
            float dL_dv = dL_dz * dz_dv;
            localDotV += dL_dv * v;
        }
        float res = reduceSum(localDotV, tid);
        if (tid == 0) SharedComm[commBase + 3] = res;
        return;
    }

    // Mode 3: Финальный градиент dL / dLogits[i]
    // (Внимание: в Mode 2 слот 3 перезаписан dotV, поэтому dL_dpTarget восстанавливаем из pTarget = exp(-RowLosses[row]) - 1e-12)
    float pTarget = max(exp(-RowLosses[row]) - 1e-12f, 0.0f);
    dL_dpTarget = -invValid / (pTarget + 1e-12f);

    float globalDotV = 0.0f;
    for (uint d = 0; d < pc.DeviceCount; d++) globalDotV += SharedComm[(row * pc.DeviceCount + d) * 4 + 3];

    float lnAlpha = log(pc.Alpha);
    for (uint i = tid; i < pc.ShardVocab; i += 256) {
        float stabX = float(Logits[rowBase + i]) - xMax;
        float powA = pow(pc.Alpha, stabX);
        float w = pc.Alpha - powA;
        float u = 1.0f / (1.0f + w);
        float v = u / sumU;
        float p = float(Probs[rowBase + i]);
        float isTgt = (int(pc.VocabOffset + i) == target) ? 1.0f : 0.0f;

        float dL_dz = dL_dpTarget * (isTgt - p) / sumZ;
        float z = p * sumZ;
        float dz_dv = z * (pc.T - 1.0f / max(1.0f - v, 1e-7f));
        float dL_dv = dL_dz * dz_dv;

        // v_i = u_i / sumU => dL/du_i = (dL/dv_i - globalDotV) / sumU
        float dL_du = (dL_dv - globalDotV) / sumU;

        // u_i = 1 / (1 + alpha - alpha^stabX) => du_i/dx_i = u_i^2 * alpha^stabX * ln(alpha)
        float du_dx = (u * u) * powA * lnAlpha;
        float gradVal = clamp(dL_du * du_dx, -60000.0f, 60000.0f);
        GradBuf[rowBase + i] = scalar_t(gradVal);
    }
}

