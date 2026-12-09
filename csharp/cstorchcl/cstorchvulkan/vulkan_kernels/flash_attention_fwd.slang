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
    float softCap;
};

[[vk::push_constant]] PushConsts pc;

[[vk::binding(0)]] StructuredBuffer<scalar_t> Q;
[[vk::binding(1)]] StructuredBuffer<scalar_t> K;
[[vk::binding(2)]] StructuredBuffer<scalar_t> V;
[[vk::binding(3)]] RWStructuredBuffer<scalar_t> O;
[[vk::binding(4)]] RWStructuredBuffer<float> L; // Всегда FP32 (совпадает с CreateUniverseBuffer(..., sizeof(float)))

#define TILE_DIM 16
#define MAX_HEAD_DIM 128
#define REG_CHUNKS 8

groupshared float sQ[TILE_DIM][MAX_HEAD_DIM];
groupshared float sK[TILE_DIM][MAX_HEAD_DIM];
groupshared float sV[TILE_DIM][MAX_HEAD_DIM];
groupshared float sS[TILE_DIM][TILE_DIM];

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
        if (qRow < pc.qSeqLen) {
            sQ[ty][d] = float(Q[baseOffsetQ + qRow * pc.headDim + d]);
        } else {
            sQ[ty][d] = 0.0f;
        }
    }

    float m_i = -3.402823466e+38f;
    float l_i = 0.0f;
    float accO[REG_CHUNKS];
    for (uint i = 0; i < 8; i++) accO[i] = 0.0f;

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
        float score = -3.402823466e+38f;

        if (qRow < pc.qSeqLen && kGlobalCol < pc.kvSeqLen) {
            if (pc.isCausal == 0 || kGlobalCol <= qGlobalPos) {
                float dot = 0.0f;
                for (uint d = 0; d < pc.headDim; d++) {
                    dot += sQ[ty][d] * sK[tx][d];
                }
                score = dot * pc.scale;
                if (pc.softCap > 0.0f) {
                    score = pc.softCap * tanh(score / pc.softCap);
                }
            }
        }
        sS[ty][tx] = score;
        GroupMemoryBarrierWithGroupSync();

        float m_ij = -3.402823466e+38f;
        for (uint j = 0; j < 16; j++) {
            m_ij = max(m_ij, sS[ty][j]);
        }

        float m_new = max(m_i, m_ij);
        float alpha = (m_i == -3.402823466e+38f) ? 0.0f : exp(m_i - m_new);

        float l_ij = 0.0f;
        for (uint j = 0; j < 16; j++) {
            float p = (sS[ty][j] == -3.402823466e+38f) ? 0.0f : exp(sS[ty][j] - m_new);
            sS[ty][j] = p;
            l_ij += p;
        }

        float l_new = l_i * alpha + l_ij;
        GroupMemoryBarrierWithGroupSync();

        uint chunks = pc.headDim / 16;
        for (uint c = 0; c < chunks; c++) {
            uint d = c * 16 + tx;
            float pv = 0.0f;
            for (uint j = 0; j < 16; j++) {
                pv += sS[ty][j] * sV[j][d];
            }
            accO[c] = accO[c] * alpha + pv;
        }

        m_i = m_new;
        l_i = l_new;
        GroupMemoryBarrierWithGroupSync();
    }

    if (qRow < pc.qSeqLen) {
        float invL = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        uint chunks = pc.headDim / 16;
        for (uint c = 0; c < chunks; c++) {
            uint d = c * 16 + tx;
            O[baseOffsetQ + qRow * pc.headDim + d] = scalar_t(accO[c] * invL);
        }

        if (tx == 0) {
            L[bh * pc.qSeqLen + qRow] = m_i + log(max(l_i, 1e-20f));
        }
    }
}

