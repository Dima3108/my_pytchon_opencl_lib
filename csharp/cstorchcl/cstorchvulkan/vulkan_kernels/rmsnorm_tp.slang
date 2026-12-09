// vulkan_kernels/rmsnorm_tp.slang
#if defined(USE_FP16)
typedef half scalar_t;
#else
typedef float scalar_t;
#endif

struct PushConsts {
    uint numRows;
    uint shardDim;
    uint totalDModel;
    uint deviceIndex;
    uint deviceCount;
    uint mode;
    float eps;
};

[[vk::push_constant]] PushConsts pc;

[[vk::binding(0)]] StructuredBuffer<scalar_t> b0;
[[vk::binding(1)]] StructuredBuffer<scalar_t> b1;
[[vk::binding(2)]] RWStructuredBuffer<scalar_t> b2;
[[vk::binding(3)]] RWStructuredBuffer<scalar_t> b3;
[[vk::binding(4)]] RWStructuredBuffer<scalar_t> b4;
[[vk::binding(5)]] RWStructuredBuffer<scalar_t> b5;
[[vk::binding(6)]] RWStructuredBuffer<float> shared_comm;

groupshared float sdata[256];

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint row = gid.x;
    uint tid = gtid.x;
    if (row >= pc.numRows) return;

    uint rowOffset = row * pc.shardDim;

    if (pc.mode == 1) {
        float localSum = 0.0f;
        for (uint i = tid; i < pc.shardDim; i += 256) {
            float val = float(b0[rowOffset + i]);
            localSum += val * val;
        }
        sdata[tid] = localSum;
        GroupMemoryBarrierWithGroupSync();

        for (uint s = 128; s > 0; s >>= 1) {
            if (tid < s) sdata[tid] += sdata[tid + s];
            GroupMemoryBarrierWithGroupSync();
        }
        if (tid == 0) {
            shared_comm[row * pc.deviceCount + pc.deviceIndex] = sdata[0];
        }
    }
    else if (pc.mode == 2) {
        if (tid == 0) {
            float totalSumSq = 0.0f;
            uint baseIdx = row * pc.deviceCount;
            for (uint d = 0; d < pc.deviceCount; d++) {
                totalSumSq += shared_comm[baseIdx + d];
            }
            sdata[0] = rsqrt((totalSumSq / float(pc.totalDModel)) + pc.eps);
            b3[row] = scalar_t(sdata[0]);
        }
        GroupMemoryBarrierWithGroupSync();

        float invRms = sdata[0];
        for (uint i = tid; i < pc.shardDim; i += 256) {
            b2[rowOffset + i] = scalar_t(float(b0[rowOffset + i]) * invRms * float(b1[i]));
        }
    }
    else if (pc.mode == 3) {
        float invRms = float(b3[row]);
        float localDot = 0.0f;

        for (uint i = tid; i < pc.shardDim; i += 256) {
            float gOut = float(b0[rowOffset + i]);
            float xVal = float(b1[rowOffset + i]);
            float gam = float(b2[i]);

            b5[rowOffset + i] = scalar_t(gOut * xVal * invRms);
            localDot += gOut * gam * xVal;
        }

        sdata[tid] = localDot;
        GroupMemoryBarrierWithGroupSync();

        for (uint s = 128; s > 0; s >>= 1) {
            if (tid < s) sdata[tid] += sdata[tid + s];
            GroupMemoryBarrierWithGroupSync();
        }
        if (tid == 0) {
            shared_comm[row * pc.deviceCount + pc.deviceIndex] = sdata[0];
        }
    }
    else if (pc.mode == 4) {
        if (tid == 0) {
            float totalDot = 0.0f;
            uint baseIdx = row * pc.deviceCount;
            for (uint d = 0; d < pc.deviceCount; d++) {
                totalDot += shared_comm[baseIdx + d];
            }
            sdata[0] = totalDot;
        }
        GroupMemoryBarrierWithGroupSync();

        float totalDot = sdata[0];
        float invRms = float(b3[row]);
        float invRms3 = invRms * invRms * invRms;
        float scale = totalDot * invRms3 / float(pc.totalDModel);

        for (uint i = tid; i < pc.shardDim; i += 256) {
            float gOut = float(b0[rowOffset + i]);
            float xVal = float(b1[rowOffset + i]);
            float gam = float(b2[i]);
            b4[rowOffset + i] = scalar_t((gOut * gam * invRms) - (xVal * scale));
        }
    }
}
