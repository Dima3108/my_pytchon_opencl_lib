// softcap.slang
#ifdef USE_FP16
typedef half ScalarType;
#else
typedef float ScalarType;
#endif

struct PushConstants
{
    uint shardCount; // Число элементов на ЭТОМ GPU
    float cap;       // Значение порога (например, 30.0f для Gemma 2)
};

[vk::push_constant]
PushConstants pc;

// Forward: y = cap * tanh(x / cap)
[shader("compute")]
[numthreads(256, 1, 1)]
void softcap_forward(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<ScalarType> x,
    RWStructuredBuffer<ScalarType> y)
{
    uint idx = tid.x;
    if (idx >= pc.shardCount) return;

    float val = float(x[idx]);
    float res = pc.cap * tanh(val / pc.cap);
    y[idx] = ScalarType(res);
}

// Backward: dy/dx = 1 - tanh^2(x / cap)
[shader("compute")]
[numthreads(256, 1, 1)]
void softcap_backward(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<ScalarType> x,
    StructuredBuffer<ScalarType> gradOut,
    RWStructuredBuffer<ScalarType> gradIn)
{
    uint idx = tid.x;
    if (idx >= pc.shardCount) return;

    float val = float(x[idx]);
    float t = tanh(val / pc.cap);
    float deriv = 1.0f - (t * t);
    gradIn[idx] = ScalarType(float(gradOut[idx]) * deriv);
}
