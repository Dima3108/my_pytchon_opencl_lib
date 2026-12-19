#if defined(USE_FP16)
typedef half scalar_t;
#else
typedef float scalar_t;
#endif

struct AddBiasPushConsts {
    uint totalElements;
    uint shardCols;
};

[[vk::push_constant]] AddBiasPushConsts pc;

[[vk::binding(0)]] StructuredBuffer<scalar_t> X;
[[vk::binding(1)]] StructuredBuffer<scalar_t> Bias;
[[vk::binding(2)]] RWStructuredBuffer<scalar_t> Y;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= pc.totalElements) return;

    uint col = idx % pc.shardCols;
    Y[idx] = scalar_t(float(X[idx]) + float(Bias[col]));
}
