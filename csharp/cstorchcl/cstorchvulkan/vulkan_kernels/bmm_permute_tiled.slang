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
    uint transA;
    uint transB;
    uint hasBias;
};

[[vk::push_constant]] PushConsts pc;

[[vk::binding(0)]] StructuredBuffer<scalar_t> A;
[[vk::binding(1)]] StructuredBuffer<scalar_t> B;
[[vk::binding(2)]] RWStructuredBuffer<scalar_t> C;
[[vk::binding(3)]] StructuredBuffer<scalar_t> Bias;

groupshared float tileA[16][16];
groupshared float tileB[16][16];

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tx = gtid.x;
    uint ty = gtid.y;

    uint row = gid.y * 16 + ty;
    uint col = gid.x * 16 + tx;
    uint batch = gid.z;

    uint offsetA = batch * pc.batchStrideA;
    uint offsetB = batch * pc.batchStrideB;
    uint offsetC = batch * pc.batchStrideC;

    float acc = 0.0f;
    uint numTiles = (pc.K + 15) / 16;

    for (uint t = 0; t < numTiles; t++) {
        uint kIdxA = t * 16 + tx;
        uint kIdxB = t * 16 + ty;

        if (row < pc.M && kIdxA < pc.K) {
            uint idxA = (pc.transA == 0) ? (row * pc.K + kIdxA) : (kIdxA * pc.M + row);
            tileA[ty][tx] = float(A[offsetA + idxA]);
        } else {
            tileA[ty][tx] = 0.0f;
        }

        if (kIdxB < pc.K && col < pc.N) {
            uint idxB = (pc.transB == 0) ? (kIdxB * pc.N + col) : (col * pc.K + kIdxB);
            tileB[ty][tx] = float(B[offsetB + idxB]);
        } else {
            tileB[ty][tx] = 0.0f;
        }

        GroupMemoryBarrierWithGroupSync();

        for (uint k = 0; k < 16; k++) {
            acc += tileA[ty][k] * tileB[k][tx];
        }

        GroupMemoryBarrierWithGroupSync();
    }

    if (row < pc.M && col < pc.N) {
        if (pc.hasBias == 1) {
            acc += float(Bias[col]);
        }
        C[offsetC + row * pc.N + col] = scalar_t(acc);
    }
}
