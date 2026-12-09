#if defined(USE_FP16)
typedef half scalar_t;
#else
typedef float scalar_t;
#endif

struct PushConsts {
    uint numRows;      // Batch * SeqLen
    uint shardVocab;   // Число токенов словаря на ЭТОМ GPU
    uint vocabOffset;  // Начальный индекс словаря ЭТОГО GPU
    uint deviceIndex;
    uint deviceCount;
    uint validCount;   // Число не-padding токенов (target >= 0)
    uint mode;         // 1 = Stage 1 (статистика), 2 = Stage 2 (Loss + dLogits)
};

[[vk::push_constant]] PushConsts pc;

[[vk::binding(0)]] StructuredBuffer<scalar_t> logits;      // [numRows, shardVocab]
[[vk::binding(1)]] StructuredBuffer<int> targets;          // [numRows]
[[vk::binding(2)]] RWStructuredBuffer<float> rowLosses;    // [numRows] (всегда FP32)
[[vk::binding(3)]] RWStructuredBuffer<scalar_t> dLogits;   // [numRows, shardVocab]
[[vk::binding(4)]] RWStructuredBuffer<float> shared_comm;  // [numRows * deviceCount * 3] (всегда FP32)

groupshared float smax[256];
groupshared float ssum[256];
groupshared float sGlobalMax;
groupshared float sGlobalLse;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint row = gid.x;
    uint tid = gtid.x;
    if (row >= pc.numRows) return;

    int targetId = targets[row];
    uint rowOffset = row * pc.shardVocab;

    // Если токен является padding-токеном (targetId < 0), обнуляем loss и градиент
    if (targetId < 0) {
        if (pc.mode == 2) {
            if (tid == 0) rowLosses[row] = 0.0f;
            for (uint i = tid; i < pc.shardVocab; i += 256) {
                dLogits[rowOffset + i] = scalar_t(0.0f);
            }
        }
        return;
    }

    // =========================================================================
    // STAGE 1: Локальный max, sum(exp) и поиск targetLogit на своём шарде словаря
    // =========================================================================
    if (pc.mode == 1) {
        float localMax = -3.402823466e+38f;
        for (uint i = tid; i < pc.shardVocab; i += 256) {
            localMax = max(localMax, float(logits[rowOffset + i]));
        }
        smax[tid] = localMax;
        GroupMemoryBarrierWithGroupSync();

        for (uint s = 128; s > 0; s >>= 1) {
            if (tid < s) smax[tid] = max(smax[tid], smax[tid + s]);
            GroupMemoryBarrierWithGroupSync();
        }
        float shardMax = smax[0];

        float localSum = 0.0f;
        for (uint i = tid; i < pc.shardVocab; i += 256) {
            localSum += exp(float(logits[rowOffset + i]) - shardMax);
        }
        ssum[tid] = localSum;
        GroupMemoryBarrierWithGroupSync();

        for (uint s = 128; s > 0; s >>= 1) {
            if (tid < s) ssum[tid] += ssum[tid + s];
            GroupMemoryBarrierWithGroupSync();
        }

        if (tid == 0) {
            float targetVal = -3.402823466e+38f;
            uint uTarget = uint(targetId);
            if (uTarget >= pc.vocabOffset && uTarget < pc.vocabOffset + pc.shardVocab) {
                targetVal = float(logits[rowOffset + (uTarget - pc.vocabOffset)]);
            }

            uint baseIdx = (row * pc.deviceCount + pc.deviceIndex) * 3;
            shared_comm[baseIdx]     = shardMax;
            shared_comm[baseIdx + 1] = ssum[0];
            shared_comm[baseIdx + 2] = targetVal;
        }
    }
    // =========================================================================
    // STAGE 2: Глобальный LogSumExp, расчёт Loss и готовых градиентов dLogits
    // =========================================================================
    else if (pc.mode == 2) {
        if (tid == 0) {
            uint rowBase = row * pc.deviceCount * 3;
            float gMax = -3.402823466e+38f;
            float gTargetLogit = -3.402823466e+38f;

            for (uint d = 0; d < pc.deviceCount; d++) {
                gMax = max(gMax, shared_comm[rowBase + d * 3]);
                gTargetLogit = max(gTargetLogit, shared_comm[rowBase + d * 3 + 2]);
            }

            float gSum = 0.0f;
            for (uint d = 0; d < pc.deviceCount; d++) {
                float dMax = shared_comm[rowBase + d * 3];
                float dSum = shared_comm[rowBase + d * 3 + 1];
                gSum += dSum * exp(dMax - gMax);
            }

            float lse = gMax + log(max(gSum, 1e-20f));
            sGlobalMax = gMax;
            sGlobalLse = lse;

            rowLosses[row] = lse - gTargetLogit;
        }
        GroupMemoryBarrierWithGroupSync();

        float lse = sGlobalLse;
        float invValid = (pc.validCount > 0) ? (1.0f / float(pc.validCount)) : 0.0f;
        uint uTarget = uint(targetId);

        for (uint i = tid; i < pc.shardVocab; i += 256) {
            float prob = exp(float(logits[rowOffset + i]) - lse);
            float isTarget = ((pc.vocabOffset + i) == uTarget) ? 1.0f : 0.0f;
            dLogits[rowOffset + i] = scalar_t((prob - isTarget) * invValid);
        }
    }
}
