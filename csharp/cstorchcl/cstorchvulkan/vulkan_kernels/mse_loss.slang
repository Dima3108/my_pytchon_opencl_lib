// mse_loss.slang
struct PushConstants
{
    uint shardCount;    // Число элементов на ЭТОМ GPU
    uint totalElements; // Полное число элементов во всем тензоре (для деления на N)
};

[vk::push_constant]
PushConstants pc;

// 1. Локальная сумма квадратов разности на каждом GPU
[shader("compute")]
[numthreads(256, 1, 1)]
void mse_partial_sq_diff<T : __BuiltinFloatingPointType>(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<T> pred,
    StructuredBuffer<T> target,
    RWStructuredBuffer<float> partialSqDiff) // Выход в FP32 для точности
{
    uint idx = tid.x;
    if (idx >= pc.shardCount) return;

    float p = __realCast<float>(pred[idx]);
    float t = __realCast<float>(target[idx]);
    float diff = p - t;
    partialSqDiff[idx] = diff * diff;
}

// 2. Градиент по входу: dL/dPred = 2 * (Pred - Target) / totalElements
[shader("compute")]
[numthreads(256, 1, 1)]
void mse_backward<T : __BuiltinFloatingPointType>(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<T> pred,
    StructuredBuffer<T> target,
    RWStructuredBuffer<T> gradPred)
{
    uint idx = tid.x;
    if (idx >= pc.shardCount) return;

    float p = __realCast<float>(pred[idx]);
    float t = __realCast<float>(target[idx]);
    float grad = 2.0f * (p - t) / float(pc.totalElements);
    gradPred[idx] = T(grad);
}
