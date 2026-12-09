#if defined(USE_FP16)
typedef half scalar_t;
#else
typedef float scalar_t;
#endif

struct PushConsts {
    uint Batch;
    uint SeqLen;
    uint ShardDim;
    uint DState;
    uint HasPrevState;
};

[[vk::push_constant]] PushConsts pc;

[[vk::binding(0)]] StructuredBuffer<scalar_t> X;            // [Batch, SeqLen, ShardDim]
[[vk::binding(1)]] StructuredBuffer<scalar_t> Gates;        // [Batch, SeqLen, 2 * DState]
[[vk::binding(2)]] StructuredBuffer<scalar_t> ReaderC;      // [Batch, SeqLen, ShardDim]
[[vk::binding(3)]] RWStructuredBuffer<float> PrevState;     // [Batch, ShardDim, DState] (глобальный буфер состояния)
[[vk::binding(4)]] RWStructuredBuffer<scalar_t> Out;        // [Batch, SeqLen, ShardDim]
[[vk::binding(5)]] RWStructuredBuffer<float> StateHistory;  // [Batch, SeqLen, ShardDim, DState]

// Backward буферы
[[vk::binding(6)]] StructuredBuffer<scalar_t> GradOut;      // [Batch, SeqLen, ShardDim]
[[vk::binding(7)]] RWStructuredBuffer<float> GradXPart;     // [Batch, SeqLen, ShardDim, DState]
[[vk::binding(8)]] RWStructuredBuffer<scalar_t> GradGatesPart; // [Batch, SeqLen, ShardDim, 2 * DState]
[[vk::binding(9)]] RWStructuredBuffer<scalar_t> GradReader; // [Batch, SeqLen, ShardDim]

float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// 1. Сканирование состояния: 1 поток = 1 элемент (b, d, s). Никаких массивов в регистрах!
[shader("compute")]
[numthreads(256, 1, 1)]
void ssm_state_scan(uint3 tid : SV_DispatchThreadID) {
    uint totalElements = pc.Batch * pc.ShardDim * pc.DState;
    if (tid.x >= totalElements) return;

    uint s = tid.x % pc.DState;
    uint tmp = tid.x / pc.DState;
    uint d = tmp % pc.ShardDim;
    uint b = tmp / pc.ShardDim;

    uint stateIdx = tid.x;
    float st = (pc.HasPrevState != 0) ? PrevState[stateIdx] : 0.0f;

    for (uint t = 0; t < pc.SeqLen; t++) {
        uint xIdx = (b * pc.SeqLen + t) * pc.ShardDim + d;
        uint gBase = (b * pc.SeqLen + t) * (2 * pc.DState);

        float v = float(X[xIdx]);
        float gA = sigmoid(float(Gates[gBase + s]));
        float gB = tanh(float(Gates[gBase + pc.DState + s]));

        st = st * gA + v * gB;

        uint histIdx = ((b * pc.SeqLen + t) * pc.ShardDim + d) * pc.DState + s;
        StateHistory[histIdx] = st;
    }

    // Сохраняем финальное состояние в глобальный буфер для следующего батча
    PrevState[stateIdx] = st;
}

// 2. Вычисление выхода Out[b, t, d] = sum_s(StateHistory[b, t, d, s]) * ReaderC[b, t, d]
[shader("compute")]
[numthreads(256, 1, 1)]
void ssm_readout_fwd(uint3 tid : SV_DispatchThreadID) {
    uint totalTokens = pc.Batch * pc.SeqLen * pc.ShardDim;
    if (tid.x >= totalTokens) return;

    uint d = tid.x % pc.ShardDim;
    uint tmp = tid.x / pc.ShardDim;
    uint t = tmp % pc.SeqLen;
    uint b = tmp / pc.SeqLen;

    uint histBase = ((b * pc.SeqLen + t) * pc.ShardDim + d) * pc.DState;
    float sumState = 0.0f;

    for (uint s = 0; s < pc.DState; s++) {
        sumState += StateHistory[histBase + s];
    }

    float c = float(ReaderC[tid.x]);
    Out[tid.x] = scalar_t(sumState * c);
}

// 3. Обратный проход по времени: 1 поток = 1 элемент (b, d, s)
[shader("compute")]
[numthreads(256, 1, 1)]
void ssm_backward_scan(uint3 tid : SV_DispatchThreadID) {
    uint totalElements = pc.Batch * pc.ShardDim * pc.DState;
    if (tid.x >= totalElements) return;

    uint s = tid.x % pc.DState;
    uint tmp = tid.x / pc.DState;
    uint d = tmp % pc.ShardDim;
    uint b = tmp / pc.ShardDim;

    float dSt = 0.0f;
    uint stateIdx = tid.x;

    for (int t = int(pc.SeqLen) - 1; t >= 0; t--) {
        uint ut = uint(t);
        uint xIdx = (b * pc.SeqLen + ut) * pc.ShardDim + d;
        uint gBase = (b * pc.SeqLen + ut) * (2 * pc.DState);
        uint histIdx = ((b * pc.SeqLen + ut) * pc.ShardDim + d) * pc.DState + s;

        float dy = float(GradOut[xIdx]);
        float v = float(X[xIdx]);
        float c = float(ReaderC[xIdx]);

        float currS = StateHistory[histIdx];
        float prevS = (t > 0)
            ? StateHistory[((b * pc.SeqLen + (ut - 1)) * pc.ShardDim + d) * pc.DState + s]
            : ((pc.HasPrevState != 0) ? PrevState[stateIdx] : 0.0f);

        float gA = sigmoid(float(Gates[gBase + s]));
        float gB = tanh(float(Gates[gBase + pc.DState + s]));

        // Градиент по состоянию
        float dS_total = dSt + dy * c;

        // Частичный вклад в GradX (потом просуммируем по DState через ReduceColumnsSum)
        GradXPart[histIdx] = dS_total * gB;

        // Частичные вклады в GradGates
// Стало (ось d вынесена вперед для прямой редукции столбцов):
        uint row = b * pc.SeqLen + ut;
        uint ggBase = (d * (pc.Batch * pc.SeqLen) + row) * (2 * pc.DState);
        GradGatesPart[ggBase + s] =scalar_t( dS_total * prevS * gA * (1.0f - gA));
        GradGatesPart[ggBase + pc.DState + s] =scalar_t( dS_total * v * (1.0f - gB * gB));

        dSt = dS_total * gA;
    }
}

// Добавьте в конец файла linear_memory_ssm.slang:

// 4. Сборка GradX и вычисление GradReader: 1 поток = 1 токен (b, t, d)
[shader("compute")]
[numthreads(256, 1, 1)]
void ssm_readout_bwd(uint3 tid : SV_DispatchThreadID) {
    uint totalTokens = pc.Batch * pc.SeqLen * pc.ShardDim;
    if (tid.x >= totalTokens) return;

    uint d = tid.x % pc.ShardDim;
    uint tmp = tid.x / pc.ShardDim;
    uint t = tmp % pc.SeqLen;
    uint b = tmp / pc.SeqLen;

    uint histBase = ((b * pc.SeqLen + t) * pc.ShardDim + d) * pc.DState;
    float dy = float(GradOut[tid.x]);

    float gradXAcc = 0.0f;
    float sumState = 0.0f;

    for (uint s = 0; s < pc.DState; s++) {
        gradXAcc += GradXPart[histBase + s];
        sumState += StateHistory[histBase + s];
    }

    // В binding 4 при Backward передаем GradX.DataBuffer
    Out[tid.x] = scalar_t(gradXAcc);
    // В binding 9 записываем GradReader
    GradReader[tid.x] = scalar_t(dy * sumState);
}

