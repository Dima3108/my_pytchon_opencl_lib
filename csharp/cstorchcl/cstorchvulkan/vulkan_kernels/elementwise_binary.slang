// elementwise_binary.slang
#ifdef USE_FP16
typedef half ScalarType;
#else
typedef float ScalarType;
#endif

struct PushConstants
{
    uint shardCount; // Число элементов на ЭТОМ GPU
    uint opType;     // 0 = Add (A + B), 1 = Mul (A * B)
};

[vk::push_constant]
PushConstants pc;

[shader("compute")]
[numthreads(256, 1, 1)]
void binary_forward(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<ScalarType> a,
    StructuredBuffer<ScalarType> b,
    RWStructuredBuffer<ScalarType> outBuf)
{
    uint idx = tid.x;
    if (idx >= pc.shardCount) return;

    float va = float(a[idx]);
    float vb = float(b[idx]);
    float res = (pc.opType == 0) ? (va + vb) : (va * vb);
    outBuf[idx] = ScalarType(res);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void binary_mul_backward(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<ScalarType> a,
    StructuredBuffer<ScalarType> b,
    StructuredBuffer<ScalarType> gradOut,
    RWStructuredBuffer<ScalarType> gradA,
    RWStructuredBuffer<ScalarType> gradB)
{
    uint idx = tid.x;
    if (idx >= pc.shardCount) return;

    float g = float(gradOut[idx]);
    gradA[idx] = ScalarType(g * float(b[idx]));
    gradB[idx] = ScalarType(g * float(a[idx]));
}
