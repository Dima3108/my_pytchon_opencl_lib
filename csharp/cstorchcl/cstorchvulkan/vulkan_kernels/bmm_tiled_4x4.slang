#if defined(USE_FP16)
typedef half scalar_t;
#else
typedef float scalar_t;
#endif

struct PushConsts {
    uint M;
    uint K;
    uint N;

    uint batchStrideA;
    uint batchStrideB;
    uint batchStrideC;

    uint strideRowA;
    uint strideColA;
    uint strideRowB;
    uint strideColB;

    uint hasBias;
};

[[vk::push_constant]] PushConsts pc;

[[vk::binding(0)]] StructuredBuffer<scalar_t> A;
[[vk::binding(1)]] StructuredBuffer<scalar_t> B;
[[vk::binding(2)]] RWStructuredBuffer<scalar_t> C;
[[vk::binding(3)]] StructuredBuffer<scalar_t> Bias;

groupshared float tileA[64][17];
groupshared float tileB[16][65];

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tx = gtid.x;
    uint ty = gtid.y;
    uint tid = ty * 16 + tx;

    uint batch = gid.z;
    uint offsetA = batch * pc.batchStrideA;
    uint offsetB = batch * pc.batchStrideB;
    uint offsetC = batch * pc.batchStrideC;

    uint groupRowBase = gid.y * 64;
    uint groupColBase = gid.x * 64;

    float acc[4][4];
    for (uint i = 0; i < 4; i++) {
        for (uint j = 0; j < 4; j++) {
            acc[i][j] = 0.0f;
        }
    }

    uint loadARow = tid / 4;
    uint loadAColBase = (tid % 4) * 4;
    uint globalARow = groupRowBase + loadARow;
    bool validARow = (globalARow < pc.M);

    uint loadBRow = tid / 16;
    uint loadBColBase = (tid % 16) * 4;

    uint numTiles = (pc.K + 15) / 16;

    for (uint t = 0; t < numTiles; t++) {
        uint kBase = t * 16;

        for (uint i = 0; i < 4; i++) {
            uint globalK = kBase + loadAColBase + i;
            tileA[loadARow][loadAColBase + i] = (validARow && globalK < pc.K)
                ? float(A[offsetA + globalARow * pc.strideRowA + globalK * pc.strideColA])
                : 0.0f;
        }

        uint globalK_B = kBase + loadBRow;
        bool validKB = (globalK_B < pc.K);
        for (uint j = 0; j < 4; j++) {
            uint globalBCol = groupColBase + loadBColBase + j;
            tileB[loadBRow][loadBColBase + j] = (validKB && globalBCol < pc.N)
                ? float(B[offsetB + globalK_B * pc.strideRowB + globalBCol * pc.strideColB])
                : 0.0f;
        }

        GroupMemoryBarrierWithGroupSync();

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

    uint outRowBase = groupRowBase + ty * 4;
    uint outColBase = groupColBase + tx * 4;

    float biasVal[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (pc.hasBias == 1) {
        for (uint j = 0; j < 4; j++) {
            uint cCol = outColBase + j;
            if (cCol < pc.N) {
                biasVal[j] = float(Bias[cCol]);
            }
        }
    }

    for (uint i = 0; i < 4; i++) {
        uint cRow = outRowBase + i;
        if (cRow < pc.M) {
            uint rowOffsetC = offsetC + cRow * pc.N;
            for (uint j = 0; j < 4; j++) {
                uint cCol = outColBase + j;
                if (cCol < pc.N) {
                    C[rowOffsetC + cCol] = scalar_t(acc[i][j] + biasVal[j]);
                }
            }
        }
    }
}
