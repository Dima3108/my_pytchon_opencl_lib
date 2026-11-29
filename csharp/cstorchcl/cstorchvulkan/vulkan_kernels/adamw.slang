// adamw.slang
#ifdef USE_FP16
typedef half ScalarType;
#else
typedef float ScalarType;
#endif

struct PushConstants
{
    uint shardCount;     // Число элементов параметра на ЭТОМ GPU
    float lr;            // Learning rate (шаг обучения)
    float beta1;         // Коэффициент первого момента (обычно 0.9)
    float beta2;         // Коэффициент второго момента (обычно 0.999)
    float eps;           // Защита от деления на 0 (обычно 1e-8)
    float weightDecay;   // Коэффициент L2-регуляризации (Decoupled Weight Decay)
    float biasCorr1;     // Предвычисленный 1.0 - pow(beta1, t) на CPU
    float biasCorr2;     // Предвычисленный 1.0 - pow(beta2, t) на CPU
};

[vk::push_constant]
PushConstants pc;

[shader("compute")]
[numthreads(256, 1, 1)]
void adamw_step(
    uint3 tid : SV_DispatchThreadID,
    RWStructuredBuffer<ScalarType> params,     // Обучаемые веса W (FP32 или FP16)
    StructuredBuffer<ScalarType> grads,        // Градиенты dL/dW (FP32 или FP16)
    RWStructuredBuffer<float> mBuf,            // Первый момент m (всегда FP32!)
    RWStructuredBuffer<float> vBuf)            // Второй момент v (всегда FP32!)
{
    uint idx = tid.x;
    if (idx >= pc.shardCount) return;

    float w = float(params[idx]);
    float g = float(grads[idx]);

    // 1. Decoupled Weight Decay (отличие AdamW от классического Adam)
    w = w - pc.lr * pc.weightDecay * w;

    // 2. Обновляем скользящие средние моментов в FP32
    float m = pc.beta1 * mBuf[idx] + (1.0f - pc.beta1) * g;
    float v = pc.beta2 * vBuf[idx] + (1.0f - pc.beta2) * (g * g);

    mBuf[idx] = m;
    vBuf[idx] = v;

    // 3. Коррекция смещения и финальный шаг обновления весов
    float mHat = m / pc.biasCorr1;
    float vHat = v / pc.biasCorr2;

    w = w - pc.lr * mHat / (sqrt(vHat) + pc.eps);

    params[idx] = ScalarType(w);
}
