// rwkv5_wkv.slang
#ifdef USE_FP16
typedef half ScalarType;
#else
typedef float ScalarType;
#endif

#define MAX_HEAD_DIM 64

struct PushConstants
{
    uint batch;
    uint seqLen;
    uint shardHeads;    // Число голов на ЭТОМ GPU
    uint headDim;       // Размерность головы (до 64)
    uint useState;      // 1 = читать и обновлять stateBuf (при генерации)
};

[vk::push_constant]
PushConstants pc;

// Forward WKV-5: R, K, V имеют форму [Batch, SeqLen, ShardHeads, HeadDim]
// U, W имеют форму [ShardHeads, HeadDim]
// State имеет форму [Batch, ShardHeads, HeadDim, HeadDim]
// В wkv5_forward:
[shader("compute")]
[numthreads(64, 1, 1)]
void wkv5_forward(
    uint3 tid: SV_DispatchThreadID,
    uint3 groupId: SV_GroupID,
    StructuredBuffer<ScalarType> rBuf,
    StructuredBuffer<ScalarType> kBuf,
    StructuredBuffer<ScalarType> vBuf,
    StructuredBuffer<float> wDecayBuf,
    StructuredBuffer<float> uBonusBuf,
    RWStructuredBuffer<float> stateBuf,
    RWStructuredBuffer<ScalarType> outBuf)
{
    uint i = tid.x;
    uint h = groupId.y;
    uint b = groupId.z;
    // ... остальной код без изменений

    if (b >= pc.batch || h >= pc.shardHeads || i >= pc.headDim) return;

    uint hdIdx = h * pc.headDim + i;
    // Вычисляем коэффициент затухания decay = exp(-exp(w)) в диапазоне (0, 1)
    float decay = exp(-exp(wDecayBuf[hdIdx]));
    float uBonus = uBonusBuf[hdIdx];

    // Загружаем строку i матрицы состояния S[b, h, i, 0..headDim-1] в регистры
    float state[MAX_HEAD_DIM];
    uint stateBase = ((b * pc.shardHeads + h) * pc.headDim + i) * pc.headDim;

    for (uint j = 0; j < pc.headDim; j++)
    {
        state[j] = (pc.useState == 1) ? stateBuf[stateBase + j] : 0.0f;
    }

    uint strideT = pc.shardHeads * pc.headDim;
    uint baseBH = b * pc.seqLen * strideT + h * pc.headDim;

    // Проходим по всем шагам времени t = 0 .. seqLen - 1
    for (uint t = 0; t < pc.seqLen; t++)
    {
        uint offset = baseBH + t * strideT;

        float k_i = float(kBuf[offset + i]);
        float v_i = float(vBuf[offset + i]);

        // Вычисляем скалярное произведение r_t * (u * k_t * v_t^T + S_{t-1})
        float y_val = 0.0f;
        for (uint j = 0; j < pc.headDim; j++)
        {
            float r_j = float(rBuf[offset + j]);
            float k_j = float(kBuf[offset + j]);
            float s_ij = state[j];

            y_val += r_j * (uBonus * k_j * v_i + s_ij);

            // Обновляем состояние S_t = decay * S_{t-1} + k_t * v_t^T
            state[j] = decay * s_ij + k_j * v_i;
        }

        outBuf[offset + i] = ScalarType(y_val);
    }

    // Сохраняем обновлённое состояние обратно в VRAM для следующего токена
    if (pc.useState == 1)
    {
        for (uint j = 0; j < pc.headDim; j++)
        {
            stateBuf[stateBase + j] = state[j];
        }
    }
}

// Backward WKV-5: вычисляет dR, dK, dV, а также частичные градиенты dW, dU по батчам
// В wkv5_backward:
[shader("compute")]
[numthreads(64, 1, 1)]
void wkv5_backward(
    uint3 tid: SV_DispatchThreadID,
    uint3 groupId: SV_GroupID,
    StructuredBuffer<ScalarType> rBuf,
    StructuredBuffer<ScalarType> kBuf,
    StructuredBuffer<ScalarType> vBuf,
    StructuredBuffer<float> wDecayBuf,
    StructuredBuffer<float> uBonusBuf,
    StructuredBuffer<ScalarType> gradOutBuf,
    RWStructuredBuffer<ScalarType> dRBuf,
    RWStructuredBuffer<ScalarType> dKBuf,
    RWStructuredBuffer<ScalarType> dVBuf,
    RWStructuredBuffer<float> dWPartBuf,
    RWStructuredBuffer<float> dUPartBuf)
{
    uint i = tid.x;
    uint h = groupId.y;
    uint b = groupId.z;

    if (b >= pc.batch || h >= pc.shardHeads || i >= pc.headDim) return;

    uint hdIdx = h * pc.headDim + i;
    float wRaw = wDecayBuf[hdIdx];
    float expW = exp(wRaw);
    float decay = exp(-expW);
    float uBonus = uBonusBuf[hdIdx];

    uint strideT = pc.shardHeads * pc.headDim;
    uint baseBH = b * pc.seqLen * strideT + h * pc.headDim;

    // 1. Прямой проход для восстановления состояния S_{T-1} и накопления dR, dU
    float state[MAX_HEAD_DIM];
    for (uint j = 0; j < pc.headDim; j++) state[j] = 0.0f;

    float acc_dU = 0.0f;

    for (uint t = 0; t < pc.seqLen; t++)
    {
        uint offset = baseBH + t * strideT;
        float k_i = float(kBuf[offset + i]);
        float v_i = float(vBuf[offset + i]);
        float g_i = float(gradOutBuf[offset + i]);

        for (uint j = 0; j < pc.headDim; j++)
        {
            float r_j = float(rBuf[offset + j]);
            float k_j = float(kBuf[offset + j]);

            // dU накапливается напрямую
            acc_dU += g_i * r_j * k_j * v_i;

            // Обновляем состояние вперед
            state[j] = decay * state[j] + k_j * v_i;
        }
    }

    // 2. Обратный проход по времени t = seqLen - 1 .. 0
    float gradState[MAX_HEAD_DIM];
    float acc_dW = 0.0f;
    for (uint j = 0; j < pc.headDim; j++) gradState[j] = 0.0f;

    for (int t = int(pc.seqLen) - 1; t >= 0; t--)
    {
        uint offset = baseBH + uint(t) * strideT;
        float k_i = float(kBuf[offset + i]);
        float v_i = float(vBuf[offset + i]);
        float g_i = float(gradOutBuf[offset + i]);

        // Откатываем состояние S_t -> S_{t-1}: S_{t-1} = (S_t - k * v^T) / decay
        float invDecay = 1.0f / max(decay, 1e-12f);

        float gradV_i = 0.0f;
        float gradK_i = 0.0f;
        float gradR_i = 0.0f;

        for (uint j = 0; j < pc.headDim; j++)
        {
            float r_j = float(rBuf[offset + j]);
            float k_j = float(kBuf[offset + j]);
            float v_j = float(vBuf[offset + j]);
            float r_i = float(rBuf[offset + i]);
            float g_j = float(gradOutBuf[offset + j]);

            float s_prev_ij = (state[j] - k_j * v_i) * invDecay;
            state[j] = s_prev_ij;

            // Градиенты через выход y_t
            gradV_i += g_i * r_j * uBonus * k_j + gradState[j] * k_j;
            gradK_i += g_j * r_i * uBonus * v_j + gradState[j] * v_j; // симметричный вклад по j
            gradR_i += g_j * (uBonus * k_i * v_j + s_prev_ij);

            // Градиент по состоянию S_{t-1} и затуханию decay
            float dS_curr = gradState[j];
            acc_dW += dS_curr * s_prev_ij * (-expW * decay);
            gradState[j] = dS_curr * decay + g_i * r_j;
        }

        dRBuf[offset + i] = ScalarType(gradR_i);
        dKBuf[offset + i] = ScalarType(gradK_i);
        dVBuf[offset + i] = ScalarType(gradV_i);
    }

    uint partIdx = (b * pc.shardHeads + h) * pc.headDim + i;
    dWPartBuf[partIdx] = acc_dW;
    dUPartBuf[partIdx] = acc_dU;
}
