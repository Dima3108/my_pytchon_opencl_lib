// kv_cache_update.slang
#ifdef USE_FP16
typedef half ScalarType;
#else
typedef float ScalarType;
#endif

struct PushConstants
{
    uint shardHeads;    // Число голов на ЭТОМ GPU
    uint newSeqLen;     // Сколько новых токенов пришло (L при Prefill, 1 при Decode)
    uint maxSeqLen;     // Максимальная ёмкость кэша
    uint headDim;       // Размерность головы
    uint posOffset;     // Позиция в кэше, начиная с которой записываем новые K и V
};

[vk::push_constant]
PushConstants pc;

[shader("compute")]
[numthreads(256, 1, 1)]
void kv_cache_write(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<ScalarType> newK,      // [1, shardHeads, newSeqLen, headDim]
    StructuredBuffer<ScalarType> newV,      // [1, shardHeads, newSeqLen, headDim]
    RWStructuredBuffer<ScalarType> cacheK,  // [1, shardHeads, maxSeqLen, headDim]
    RWStructuredBuffer<ScalarType> cacheV)  // [1, shardHeads, maxSeqLen, headDim]
{
    uint idx = tid.x;
    uint totalNewElems = pc.shardHeads * pc.newSeqLen * pc.headDim;
    if (idx >= totalNewElems) return;

    // Декодируем координаты в newK / newV: (h, s, d)
    uint d = idx % pc.headDim;
    uint tmp = idx / pc.headDim;
    uint s = tmp % pc.newSeqLen;
    uint h = tmp / pc.newSeqLen;

    uint targetPos = pc.posOffset + s;
    if (targetPos >= pc.maxSeqLen) return;

    uint cacheIdx = (h * pc.maxSeqLen + targetPos) * pc.headDim + d;

    cacheK[cacheIdx] = newK[idx];
    cacheV[cacheIdx] = newV[idx];
}
