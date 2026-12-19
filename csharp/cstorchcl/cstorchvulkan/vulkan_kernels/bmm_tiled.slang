#if defined(USE_FP16)
typedef half scalar_t;
#else
typedef float scalar_t;
#endif

struct BmmPushConsts {
    uint M;
    uint K;
    uint N;

    uint batchStrideA;
    uint batchStrideB;
    uint batchStrideC;

    uint transA;
    uint transB;
};

[[vk::push_constant]] BmmPushConsts pc;

[[vk::binding(0)]] StructuredBuffer<scalar_t> A;
[[vk::binding(1)]] StructuredBuffer<scalar_t> B;
[[vk::binding(2)]] RWStructuredBuffer<scalar_t> C;

// Тайл 64x64 с глубиной шага 16 по K (+1 padding убирает bank conflicts)
groupshared float tileA[64][17];
groupshared float tileB[16][65];

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tx = gtid.x; // 0..15
    uint ty = gtid.y; // 0..15
    uint tid = ty * 16 + tx; // 0..255

    uint batch = gid.z;
    uint offsetA = batch * pc.batchStrideA;
    uint offsetB = batch * pc.batchStrideB;
    uint offsetC = batch * pc.batchStrideC;

    uint groupRowBase = gid.y * 64;
    uint groupColBase = gid.x * 64;

    // 16 аккумуляторов на поток (4x4)
    float acc[4][4];
    for (uint i = 0; i < 4; i++) {
        for (uint j = 0; j < 4; j++) {
            acc[i][j] = 0.0f;
        }
    }

    // Координаты загрузки для tileA [64][16] (по 4 элемента на поток)
    uint loadARow = tid / 4;           // 0..63
    uint loadAColBase = (tid % 4) * 4; // 0, 4, 8, 12
    uint globalARow = groupRowBase + loadARow;
    bool validARow = (globalARow < pc.M);

    // Координаты загрузки для tileB [16][64] (по 4 элемента на поток)
    uint loadBRow = tid / 16;          // 0..15
    uint loadBColBase = (tid % 16) * 4; // 0, 4, 8, ..., 60

    uint numTiles = (pc.K + 15) / 16;

    for (uint t = 0; t < numTiles; t++) {
        uint kBase = t * 16;

        // 1. Загрузка A в shared memory
        for (uint i = 0; i < 4; i++) {
            uint globalK = kBase + loadAColBase + i;
            if (validARow && globalK < pc.K) {
                uint idxA = (pc.transA == 0)
                    ? (globalARow * pc.K + globalK)
                    : (globalK * pc.M + globalARow);
                tileA[loadARow][loadAColBase + i] = float(A[offsetA + idxA]);
            } else {
                tileA[loadARow][loadAColBase + i] = 0.0f;
            }
        }

        // 2. Загрузка B в shared memory
        uint globalK_B = kBase + loadBRow;
        bool validKB = (globalK_B < pc.K);
        for (uint j = 0; j < 4; j++) {
            uint globalBCol = groupColBase + loadBColBase + j;
            if (validKB && globalBCol < pc.N) {
                uint idxB = (pc.transB == 0)
                    ? (globalK_B * pc.N + globalBCol)
                    : (globalBCol * pc.K + globalK_B);
                tileB[loadBRow][loadBColBase + j] = float(B[offsetB + idxB]);
            } else {
                tileB[loadBRow][loadBColBase + j] = 0.0f;
            }
        }

        GroupMemoryBarrierWithGroupSync();

        // 3. Вычисление блока 4x4 в регистрах
        for (uint k = 0; k < 16; k++) {
            for (uint i = 0; i < 4; i++) {
                float aVal = tileA[ty * 4 + i][k];
                for (uint j = 0; j < 4; j++) {
                    acc[i][j] += aVal * tileB[k][tx * 4 + j];
                }
            }
        }

        GroupMemoryBarrierWithGroupSync();
    }

    // 4. Запись результата в глобальную память C
    uint outRowBase = groupRowBase + ty * 4;
    uint outColBase = groupColBase + tx * 4;

    for (uint i = 0; i < 4; i++) {
        uint cRow = outRowBase + i;
        if (cRow < pc.M) {
            uint rowOffsetC = offsetC + cRow * pc.N;
            for (uint j = 0; j < 4; j++) {
                uint cCol = outColBase + j;
                if (cCol < pc.N) {
                    C[rowOffsetC + cCol] = scalar_t(acc[i][j]);
                }
            }
        }
    }
}
