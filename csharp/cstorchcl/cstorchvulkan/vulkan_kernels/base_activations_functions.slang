// base_activations_functions.slang

// ============================================================================
// 1. МАТЕМАТИЧЕСКИЕ ФУНКЦИИ (FORWARD)
// ============================================================================

T nn_sin<T : __BuiltinFloatingPointType>(T x) { return sin(x); }
T nn_cos<T : __BuiltinFloatingPointType>(T x) { return cos(x); }
T nn_tanh<T : __BuiltinFloatingPointType>(T x) { return tanh(x); }

T nn_relu<T : __BuiltinFloatingPointType>(T x)
{
    return max(x, T(0.0));
}

T nn_elu<T : __BuiltinFloatingPointType>(T x, T alpha)
{
    return x > T(0.0) ? x : alpha * (exp(x) - T(1.0));
}

T nn_sigmoid<T : __BuiltinFloatingPointType>(T x)
{
    return T(1.0) / (T(1.0) + exp(-x));
}

T nn_silu<T : __BuiltinFloatingPointType>(T x)
{
    return x * nn_sigmoid(x);
}

T nn_gelu<T : __BuiltinFloatingPointType>(T x)
{
    // Используем float внутри для точности аппроксимации tanh, затем приводим обратно к T
    float xf = __realCast<float>(x);
    float x_cubed = xf * xf * xf;
    float inner = 0.79788456f * (xf + 0.044715f * x_cubed);
    return T(0.5f * xf * (1.0f + tanh(inner)));
}

// ============================================================================
// 2. ПРОИЗВОДНЫЕ ПО X (BACKWARD)
// ============================================================================

T nn_sin_backward<T : __BuiltinFloatingPointType>(T x, T grad_out)
{
    return grad_out * cos(x);
}

T nn_cos_backward<T : __BuiltinFloatingPointType>(T x, T grad_out)
{
    return grad_out * (-sin(x));
}

T nn_tanh_backward<T : __BuiltinFloatingPointType>(T x, T grad_out)
{
    T t = tanh(x);
    return grad_out * (T(1.0) - t * t);
}

T nn_relu_backward<T : __BuiltinFloatingPointType>(T x, T grad_out)
{
    return x > T(0.0) ? grad_out : T(0.0);
}

T nn_elu_backward<T : __BuiltinFloatingPointType>(T x, T grad_out, T alpha)
{
    return x > T(0.0) ? grad_out : grad_out * alpha * exp(x);
}

T nn_sigmoid_backward<T : __BuiltinFloatingPointType>(T x, T grad_out)
{
    T s = nn_sigmoid(x);
    return grad_out * s * (T(1.0) - s);
}

T nn_silu_backward<T : __BuiltinFloatingPointType>(T x, T grad_out)
{
    T s = nn_sigmoid(x);
    // d/dx [x * sig(x)] = sig(x) * (1 + x * (1 - sig(x)))
    return grad_out * (s + x * s * (T(1.0) - s));
}

T nn_gelu_backward<T : __BuiltinFloatingPointType>(T x, T grad_out)
{
    float xf = __realCast<float>(x);
    float x2 = xf * xf;
    float x3 = x2 * xf;
    const float k = 0.79788456f; // sqrt(2/pi)
    const float c = 0.044715f;
    
    float inner = k * (xf + c * x3);
    float tanh_inner = tanh(inner);
    float sech2 = 1.0f - tanh_inner * tanh_inner;
    float d_inner = k * (1.0f + 3.0f * c * x2);
    
    float grad = 0.5f * (1.0f + tanh_inner) + 0.5f * xf * sech2 * d_inner;
    return grad_out * T(grad);
}

// ============================================================================
// 3. COMPUTE ENTRY POINTS (Универсальные ядра для диспетчера)
// ============================================================================

struct PushConstants
{
    uint count;     // Количество элементов в текущем шарде GPU
    uint opType;    // Код операции (0=Sin, 1=Cos, 2=Tanh, 3=ReLU, 4=ELU, 5=Sigmoid, 6=SiLU, 7=GELU)
    float alpha;    // Дополнительный параметр (например, alpha для ELU)
};

[vk::push_constant]
PushConstants pc;

// Обобщенный Compute-шейдер для Forward прохода
[shader("compute")]
[numthreads(256, 1, 1)]
void activation_forward<T : __BuiltinFloatingPointType>(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<T> inputBuf,
    RWStructuredBuffer<T> outputBuf)
{
    uint idx = tid.x;
    if (idx >= pc.count) return;

    T x = inputBuf[idx];
    T res = T(0.0);

    switch (pc.opType)
    {
        case 0: res = nn_sin(x); break;
        case 1: res = nn_cos(x); break;
        case 2: res = nn_tanh(x); break;
        case 3: res = nn_relu(x); break;
        case 4: res = nn_elu(x, T(pc.alpha)); break;
        case 5: res = nn_sigmoid(x); break;
        case 6: res = nn_silu(x); break;
        case 7: res = nn_gelu(x); break;
    }

    outputBuf[idx] = res;
}

// Обобщенный Compute-шейдер для Backward прохода (считает по X)
[shader("compute")]
[numthreads(256, 1, 1)]
void activation_backward<T : __BuiltinFloatingPointType>(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<T> xBuf,
    StructuredBuffer<T> gradOutBuf,
    RWStructuredBuffer<T> gradInBuf)
{
    uint idx = tid.x;
    if (idx >= pc.count) return;

    T x = xBuf[idx];
    T gOut = gradOutBuf[idx];
    T gIn = T(0.0);

    switch (pc.opType)
    {
        case 0: gIn = nn_sin_backward(x, gOut); break;
        case 1: gIn = nn_cos_backward(x, gOut); break;
        case 2: gIn = nn_tanh_backward(x, gOut); break;
        case 3: gIn = nn_relu_backward(x, gOut); break;
        case 4: gIn = nn_elu_backward(x, gOut, T(pc.alpha)); break;
        case 5: gIn = nn_sigmoid_backward(x, gOut); break;
        case 6: gIn = nn_silu_backward(x, gOut); break;
        case 7: gIn = nn_gelu_backward(x, gOut); break;
    }

    gradInBuf[idx] = gIn;
}
