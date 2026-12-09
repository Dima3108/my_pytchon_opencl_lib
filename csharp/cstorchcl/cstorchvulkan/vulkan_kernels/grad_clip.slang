#if defined(USE_FP16)
typedef half scalar_t;
#else
typedef float scalar_t;
#endif

struct PushConsts {
    uint Count;
    float Scale;
};

[[vk::push_constant]] PushConsts pc;

[[vk::binding(0)]] RWStructuredBuffer<scalar_t> Grad;
[[vk::binding(1)]] RWStructuredBuffer<float> PartialSums; // [NumGroups]

groupshared float sdata[256];

[shader("compute")]
[numthreads(256, 1, 1)]
void grad_norm_sq(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    float val = 0.0f;
    if (tid.x < pc.Count) {
        float g = float(Grad[tid.x]);
        val = g * g;
    }

    sdata[gtid.x] = val;
    GroupMemoryBarrierWithGroupSync();

    for (uint s = 128; s > 0; s >>= 1) {
        if (gtid.x < s) {
            sdata[gtid.x] += sdata[gtid.x + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (gtid.x == 0) {
        PartialSums[gid.x] = sdata[0];
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void grad_scale(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.Count) return;
    Grad[tid.x] = scalar_t(float(Grad[tid.x]) * pc.Scale);
}
