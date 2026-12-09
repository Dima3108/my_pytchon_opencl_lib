#if defined(USE_FP16)
typedef half scalar_t;
#else
typedef float scalar_t;
#endif

struct PushConsts {
    uint batchHeads;
    uint seqLen;
    uint headDim;
    float scale;
    uint isCausal;
    uint mode;    // 1 = Compute D, 2 = Compute dQ, 3 = Compute dK & dV
    float baseC;  // Параметр c > e (например, 1.7 * 2.7182818)
};

[[vk::push_constant]] PushConsts pc;

[[vk::binding(0)]] StructuredBuffer<scalar_t> Q;
[[vk::binding(1)]] StructuredBuffer<scalar_t> K;
[[vk::binding(2)]] StructuredBuffer<scalar_t> V;
[[vk::binding(3)]] StructuredBuffer<scalar_t> O;
[[vk::binding(4)]] StructuredBuffer<scalar_t> dO;
[[vk::binding(5)]] StructuredBuffer<float> L;      // Всегда FP32: log(sum_f)
[[vk::binding(6)]] RWStructuredBuffer<float> D;    // Всегда FP32
[[vk::binding(7)]] RWStructuredBuffer<scalar_t> dQ;
[[vk::binding(8)]] RWStructuredBuffer<scalar_t> dK;
[[vk::binding(9)]] RWStructuredBuffer<scalar_t> dV;

#define TILE_DIM 16
#define MAX_HEAD_DIM 128
#define REG_CHUNKS 8

groupshared float sA[TILE_DIM][MAX_HEAD_DIM];
groupshared float sB[TILE_DIM][MAX_HEAD_DIM];
groupshared float sC[TILE_DIM][MAX_HEAD_DIM];
groupshared float sMat1[TILE_DIM][TILE_DIM];
groupshared float sMat2[TILE_DIM][TILE_DIM];

// Вычисляет пару (f(s), f'(s)/f(s)) для колоколообразной функции f(s) = e^s / (1 + c^s)
float2 bell_val_and_log_deriv(float s, float ratioR, float lnC) {
    if (s < -40.0f || s > 50.0f) return float2(0.0f, 0.0f);
    float invExp = exp(-s);
    float powR = pow(ratioR, s);
    float denom = invExp + powR;
    float fVal = 1.0f / denom;
    float logDeriv = 1.0f - (powR * lnC) / denom;
    return float2(fVal, logDeriv);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tx = gtid.x;
    uint ty = gtid.y;
    uint blockIdx = gid.x;
    uint bh = gid.y;

    if (bh >= pc.batchHeads) return;
    uint baseOffset = bh * pc.seqLen * pc.headDim;

    float ratioR = pc.baseC / 2.718281828f;
    float lnC = log(pc.baseC);

    // MODE 1: D[row] = sum_d(dO[row, d] * O[row, d])
    if (pc.mode == 1) {
        uint row = blockIdx * 16 + ty;
        float partial = 0.0f;
        if (row < pc.seqLen) {
            for (uint d = tx; d < pc.headDim; d += 16) {
                uint addr = baseOffset + row * pc.headDim + d;
                partial += float(dO[addr]) * float(O[addr]);
            }
        }
        sMat1[ty][tx] = partial;
        GroupMemoryBarrierWithGroupSync();

        if (tx == 0 && row < pc.seqLen) {
            float sumD = 0.0f;
            for (uint j = 0; j < 16; j++) sumD += sMat1[ty][j];
            D[bh * pc.seqLen + row] = sumD;
        }
        return;
    }

    // MODE 2: Вычисляем dQ
    if (pc.mode == 2) {
        uint qRow = blockIdx * 16 + ty;
        float sumF = (qRow < pc.seqLen) ? exp(L[bh * pc.seqLen + qRow]) : 1.0f;
        float invSumF = (sumF > 1e-12f) ? (1.0f / sumF) : 0.0f;
        float d_val = (qRow < pc.seqLen) ? D[bh * pc.seqLen + qRow] : 0.0f;

        for (uint d = tx; d < pc.headDim; d += 16) {
            if (qRow < pc.seqLen) {
                uint addr = baseOffset + qRow * pc.headDim + d;
                sA[ty][d] = float(Q[addr]);
                sB[ty][d] = float(dO[addr]);
            } else {
                sA[ty][d] = 0.0f;
                sB[ty][d] = 0.0f;
            }
        }

        float accdQ[REG_CHUNKS];
        for (uint i = 0; i < 8; i++) accdQ[i] = 0.0f;
        GroupMemoryBarrierWithGroupSync();

        uint maxKvSeq = (pc.isCausal == 1) ? min(pc.seqLen, (blockIdx + 1) * 16) : pc.seqLen;
        uint numKvBlocks = (maxKvSeq + 15) / 16;

        for (uint kvBlock = 0; kvBlock < numKvBlocks; kvBlock++) {
            uint kvRow = kvBlock * 16 + ty;

            for (uint d = tx; d < pc.headDim; d += 16) {
                sC[ty][d] = (kvRow < pc.seqLen) ? float(K[baseOffset + kvRow * pc.headDim + d]) : 0.0f;
            }
            GroupMemoryBarrierWithGroupSync();

            uint kCol = kvBlock * 16 + tx;
            float p_val = 0.0f;
            float logDeriv = 0.0f;
            if (qRow < pc.seqLen && kCol < pc.seqLen && (pc.isCausal == 0 || kCol <= qRow)) {
                float dotQK = 0.0f;
                for (uint d = 0; d < pc.headDim; d++) dotQK += sA[ty][d] * sC[tx][d];
                float2 fd = bell_val_and_log_deriv(dotQK * pc.scale, ratioR, lnC);
                p_val = fd.x * invSumF;
                logDeriv = fd.y;
            }
            sMat1[ty][tx] = p_val;
            sMat2[ty][tx] = logDeriv;
            GroupMemoryBarrierWithGroupSync();

            for (uint d = tx; d < pc.headDim; d += 16) {
                sC[ty][d] = (kvRow < pc.seqLen) ? float(V[baseOffset + kvRow * pc.headDim + d]) : 0.0f;
            }
            GroupMemoryBarrierWithGroupSync();

            float dS_val = 0.0f;
            if (qRow < pc.seqLen && kCol < pc.seqLen && (pc.isCausal == 0 || kCol <= qRow)) {
                float dotdOV = 0.0f;
                for (uint d = 0; d < pc.headDim; d++) dotdOV += sB[ty][d] * sC[tx][d];
                // dS_ij = P_ij * (dot(dO, V) - D_i) * scale * (f'(s_ij) / f(s_ij))
                dS_val = sMat1[ty][tx] * (dotdOV - d_val) * pc.scale * sMat2[ty][tx];
            }
            GroupMemoryBarrierWithGroupSync();
            sMat2[ty][tx] = dS_val;
            GroupMemoryBarrierWithGroupSync();

            for (uint d = tx; d < pc.headDim; d += 16) {
                sC[ty][d] = (kvRow < pc.seqLen) ? float(K[baseOffset + kvRow * pc.headDim + d]) : 0.0f;
            }
            GroupMemoryBarrierWithGroupSync();

            uint chunks = (pc.headDim + 15) / 16;
            for (uint c = 0; c < chunks; c++) {
                uint d = c * 16 + tx;
                if (d < pc.headDim) {
                    float sum = 0.0f;
                    for (uint j = 0; j < 16; j++) sum += sMat2[ty][j] * sC[j][d];
                    accdQ[c] += sum;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }

        if (qRow < pc.seqLen) {
            uint chunks = (pc.headDim + 15) / 16;
            for (uint c = 0; c < chunks; c++) {
                uint d = c * 16 + tx;
                if (d < pc.headDim) {
                    dQ[baseOffset + qRow * pc.headDim + d] = scalar_t(accdQ[c]);
                }
            }
        }
        return;
    }

    // MODE 3: Вычисляем dK и dV
    if (pc.mode == 3) {
        uint kvRow = blockIdx * 16 + ty;

        for (uint d = tx; d < pc.headDim; d += 16) {
            if (kvRow < pc.seqLen) {
                uint addr = baseOffset + kvRow * pc.headDim + d;
                sA[ty][d] = float(K[addr]);
                sB[ty][d] = float(V[addr]);
            } else {
                sA[ty][d] = 0.0f;
                sB[ty][d] = 0.0f;
            }
        }

        float accdK[REG_CHUNKS];
        float accdV[REG_CHUNKS];
        for (uint i = 0; i < 8; i++) { accdK[i] = 0.0f; accdV[i] = 0.0f; }
        GroupMemoryBarrierWithGroupSync();

        uint startQBlock = (pc.isCausal == 1) ? blockIdx : 0;
        uint numQBlocks = (pc.seqLen + 15) / 16;

        for (uint qBlock = startQBlock; qBlock < numQBlocks; qBlock++) {
            uint qRow = qBlock * 16 + ty;

            for (uint d = tx; d < pc.headDim; d += 16) {
                sC[ty][d] = (qRow < pc.seqLen) ? float(Q[baseOffset + qRow * pc.headDim + d]) : 0.0f;
            }
            GroupMemoryBarrierWithGroupSync();

            uint qGlobal = qBlock * 16 + ty;
            uint kGlobal = blockIdx * 16 + tx;
            float p_val = 0.0f;
            float logDeriv = 0.0f;
            if (qGlobal < pc.seqLen && kGlobal < pc.seqLen && (pc.isCausal == 0 || kGlobal <= qGlobal)) {
                float dotQK = 0.0f;
                for (uint d = 0; d < pc.headDim; d++) dotQK += sC[ty][d] * sA[tx][d];
                float sumF = exp(L[bh * pc.seqLen + qGlobal]);
                float invSumF = (sumF > 1e-12f) ? (1.0f / sumF) : 0.0f;
                float2 fd = bell_val_and_log_deriv(dotQK * pc.scale, ratioR, lnC);
                p_val = fd.x * invSumF;
                logDeriv = fd.y;
            }
            sMat1[ty][tx] = p_val;
            sMat2[ty][tx] = logDeriv;
            GroupMemoryBarrierWithGroupSync();

            for (uint d = tx; d < pc.headDim; d += 16) {
                sC[ty][d] = (qRow < pc.seqLen) ? float(dO[baseOffset + qRow * pc.headDim + d]) : 0.0f;
            }
            GroupMemoryBarrierWithGroupSync();

            uint chunks = (pc.headDim + 15) / 16;
            for (uint c = 0; c < chunks; c++) {
                uint d = c * 16 + tx;
                if (d < pc.headDim) {
                    float sumV = 0.0f;
                    for (uint q = 0; q < 16; q++) sumV += sMat1[q][ty] * sC[q][d];
                    accdV[c] += sumV;
                }
            }

            float dS_val = 0.0f;
            if (qGlobal < pc.seqLen && kGlobal < pc.seqLen && (pc.isCausal == 0 || kGlobal <= qGlobal)) {
                float dotdOV = 0.0f;
                for (uint d = 0; d < pc.headDim; d++) dotdOV += sC[ty][d] * sB[tx][d];
                dS_val = sMat1[ty][tx] * (dotdOV - D[bh * pc.seqLen + qGlobal]) * pc.scale * sMat2[ty][tx];
            }
            GroupMemoryBarrierWithGroupSync();
            sMat2[ty][tx] = dS_val;
            GroupMemoryBarrierWithGroupSync();

            for (uint d = tx; d < pc.headDim; d += 16) {
                sC[ty][d] = (qRow < pc.seqLen) ? float(Q[baseOffset + qRow * pc.headDim + d]) : 0.0f;
            }
            GroupMemoryBarrierWithGroupSync();

            for (uint c = 0; c < chunks; c++) {
                uint d = c * 16 + tx;
                if (d < pc.headDim) {
                    float sumK = 0.0f;
                    for (uint q = 0; q < 16; q++) sumK += sMat2[q][ty] * sC[q][d];
                    accdK[c] += sumK;
                }

}
GroupMemoryBarrierWithGroupSync();
}
if (kvRow < pc.seqLen) {
uint chunks = (pc.headDim + 15) / 16;
for (uint c = 0; c < chunks; c++) {
uint d = c * 16 + tx;
if (d < pc.headDim) {
uint addr = baseOffset + kvRow * pc.headDim + d;
dK[addr] = scalar_t(accdK[c]);
dV[addr] = scalar_t(accdV[c]);
}
}
}
}
}