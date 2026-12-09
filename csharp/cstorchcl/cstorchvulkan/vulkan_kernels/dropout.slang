#if defined(USE_FP16)
typedef half scalar_t;
#else
typedef float scalar_t;
#endif

struct PushConsts {
    uint ShardCount;
    uint Seed;
    float Prob;   // Вероятность обнуления (например, 0.1)
    float Scale;  // 1.0f / (1.0f - Prob)
};

[[vk::push_constant]] PushConsts pc;

[[vk::binding(0)]] StructuredBuffer<scalar_t> X;
[[vk::binding(1)]] RWStructuredBuffer<scalar_t> Y;
[[vk::binding(2)]] RWStructuredBuffer<uint> Mask;      // 1 = сохранен, 0 = обнулен
[[vk::binding(3)]] StructuredBuffer<scalar_t> GradOut;
[[vk::binding(4)]] RWStructuredBuffer<scalar_t> GradIn;

// Быстрый безсостояний хэш (PCG / Philox-lite) для генерации U(0, 1) на GPU
float rand_uniform(uint idx, uint seed) {
    uint state = idx * 747796405u + seed * 2891336453u + 277803737u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    word = (word >> 22u) ^ word;
    return float(word) / 4294967296.0f;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void dropout_forward(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.ShardCount) return;

    float r = rand_uniform(tid.x, pc.Seed);
    if (r < pc.Prob) {
        Mask[tid.x] = 0u;
        Y[tid.x] = scalar_t(0.0f);
    } else {
        Mask[tid.x] = 1u;
        Y[tid.x] = scalar_t(float(X[tid.x]) * pc.Scale);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void dropout_backward(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.ShardCount) return;

    uint keep = Mask[tid.x];
    GradIn[tid.x] = (keep != 0u) ? scalar_t(float(GradOut[tid.x]) * pc.Scale) : scalar_t(0.0f);
}

