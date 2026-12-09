#if defined(USE_FP16)
typedef half scalar_t;
#else
typedef float scalar_t;
#endif

struct PushConsts {
    uint batchHeads;
    uint shardQHeads;
    uint numGroups;
    uint qSeqLen;
    uint kvSeqLen;
    uint kvStrideSeq;
    uint headDim;
    float scale;
    uint isCausal;
    uint posOffset;
    float baseC; // Параметр c > e (например, 1.7 * 2.7182818 = 4.621079)
};

[[vk::push_constant]] PushConsts pc;

[[vk::binding(0)]] StructuredBuffer<scalar_t> Q;
[[vk::binding(1)]] StructuredBuffer<scalar_t> K;
[[vk::binding(2)]] StructuredBuffer<scalar_t> V;
[[vk::binding(3)]] RWStructuredBuffer<scalar_t> O;
[[vk::binding(4)]] RWStructuredBuffer<float> L; // Всегда FP32: сохраняем log(sum_f)

#define TILE_DIM 16
#define MAX_HEAD_DIM 128
#define REG_CHUNKS 8

groupshared float sQ[TILE_DIM][MAX_HEAD_DIM];
groupshared float sK[TILE_DIM][MAX_HEAD_DIM];
groupshared float sV[TILE_DIM][MAX_HEAD_DIM];
groupshared float sS[TILE_DIM][TILE_DIM];

// Численно устойчивая колоколообразная функция f(s) = e^s / (1 + c^s) = 1 / (e^(-s) + (c/e)^s)
float bell_activation(float s, float ratioR) {
    if (s < -40.0f || s > 50.0f) return 0.0f;
    float invExp = exp(-s);
    float powR = pow(ratioR, s);
    return 1.0f / (invExp + powR);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tx = gtid.x;
    uint ty = gtid.y;
    uint qBlockIdx = gid.x;
    uint bh = gid.y;

    if (bh >= pc.batchHeads) return;

    uint batchIdx = bh / pc.shardQHeads;
    uint qHeadIdx = bh % pc.shardQHeads;
    uint shardKvHeads = pc.shardQHeads / pc.numGroups;
    uint kvHeadIdx = qHeadIdx / pc.numGroups;
    uint kvBh = batchIdx * shardKvHeads + kvHeadIdx;

    uint qRow = qBlockIdx * 16 + ty;
    uint baseOffsetQ = bh * pc.qSeqLen * pc.headDim;
    uint baseOffsetKV = kvBh * pc.kvStrideSeq * pc.headDim;

    for (uint d = tx; d < pc.headDim; d += 16) {
        sQ[ty][d] = (qRow < pc.qSeqLen) ? float(Q[baseOffsetQ + qRow * pc.headDim + d]) : 0.0f;
    }

    float l_i = 0.0f;
    float accO[REG_CHUNKS];
    for (uint i = 0; i < 8; i++) accO[i] = 0.0f;

    float ratioR = pc.baseC / 2.718281828f;
    GroupMemoryBarrierWithGroupSync();

    uint maxGlobalQPos = pc.posOffset + (qBlockIdx + 1) * 16;
    uint maxKvSeq = (pc.isCausal == 1) ? min(pc.kvSeqLen, maxGlobalQPos) : pc.kvSeqLen;
    uint numKvBlocks = (maxKvSeq + 15) / 16;

    for (uint kvBlock = 0; kvBlock < numKvBlocks; kvBlock++) {
        uint kvRow = kvBlock * 16 + ty;

        for (uint d = tx; d < pc.headDim; d += 16) {
            if (kvRow < pc.kvSeqLen) {
                uint kvAddr = baseOffsetKV + kvRow * pc.headDim + d;
                sK[ty][d] = float(K[kvAddr]);
                sV[ty][d] = float(V[kvAddr]);
            } else {
                sK[ty][d] = 0.0f;
                sV[ty][d] = 0.0f;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        uint kGlobalCol = kvBlock * 16 + tx;
        uint qGlobalPos = pc.posOffset + qRow;
        float w_val = 0.0f;

        if (qRow < pc.qSeqLen && kGlobalCol < pc.kvSeqLen) {
            if (pc.isCausal == 0 || kGlobalCol <= qGlobalPos) {
                float dot = 0.0f;
                for (uint d = 0; d < pc.headDim; d++) {
                    dot += sQ[ty][d] * sK[tx][d];
                }
                w_val = bell_activation(dot * pc.scale, ratioR);
            }
        }
        sS[ty][tx] = w_val;
        GroupMemoryBarrierWithGroupSync();

        // Накапливаем знаменатель l_i = sum_j f(s_ij)
        for (uint j = 0; j < 16; j++) {
            l_i += sS[ty][j];
        }

        // Умножаем веса внимания f(s_ij) на V
        uint chunks = (pc.headDim + 15) / 16;
        for (uint c = 0; c < chunks; c++) {
            uint d = c * 16 + tx;
            if (d < pc.headDim) {
                float pv = 0.0f;
                for (uint j = 0; j < 16; j++) {
                    pv += sS[ty][j] * sV[j][d];
                }
                accO[c] += pv;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (qRow < pc.qSeqLen) {
        float invL = (l_i > 1e-12f) ? (1.0f / l_i) : 0.0f;
        uint chunks = (pc.headDim + 15) / 16;
        for (uint c = 0; c < chunks; c++) {
            uint d = c * 16 + tx;
            if (d < pc.headDim) {
                O[baseOffsetQ + qRow * pc.headDim + d] = scalar_t(accO[c] * invL);
            }
        }

        if (tx == 0) {
            L[bh * pc.qSeqLen + qRow] = log(max(l_i, 1e-20f));
        }
    }
}
