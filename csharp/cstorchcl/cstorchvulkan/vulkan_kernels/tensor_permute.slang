#if defined(USE_FP16)
typedef half ScalarType;
#else
typedef float ScalarType;
#endif

struct PermutePushConstants {
    uint totalElements; // Число элементов в локальном шарде GPU
    uint rank;          // Любое число измерений (2, 3, 4, 5, 6, ...)
};

[[vk::push_constant]] PermutePushConstants permPc;

[[vk::binding(0)]] StructuredBuffer<ScalarType> src;
[[vk::binding(1)]] RWStructuredBuffer<ScalarType> dst;
// Метаданные формы в VRAM: [inShape[0..rank-1], mappedOutStride[0..rank-1]]
[[vk::binding(2)]] StructuredBuffer<uint> layoutMeta;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= permPc.totalElements) return;

    uint rem = idx;
    uint outIdx = 0;

    // Один обратный проход по осям без локальных массивов coords[]!
    for (int d = int(permPc.rank) - 1; d >= 0; d--) {
        uint dimSize = layoutMeta[d];
        uint coord = rem % dimSize;
        rem /= dimSize;
        outIdx += coord * layoutMeta[permPc.rank + uint(d)];
    }

    dst[outIdx] = src[idx];
}
