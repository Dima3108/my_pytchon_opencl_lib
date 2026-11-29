// embedding.slang
#ifdef USE_FP16
typedef half ScalarType;
#else
typedef float ScalarType;
#endif

struct PushConstants
{
    uint totalTokens;   // Batch * SeqLen
    uint shardDModel;   // Ширина столбцов на ЭТОМ GPU
    uint vocabSize;
};

[vk::push_constant]
PushConstants pc;

[shader("compute")]
[numthreads(256, 1, 1)]
void embedding_forward(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<int> tokenIds,          // [totalTokens] (полная копия на каждом GPU)
    StructuredBuffer<ScalarType> weightTable,// [vocabSize, shardDModel]
    RWStructuredBuffer<ScalarType> outEmb)   // [totalTokens, shardDModel]
{
    uint idx = tid.x;
    uint totalElems = pc.totalTokens * pc.shardDModel;
    if (idx >= totalElems) return;

    uint tokenPos = idx / pc.shardDModel;
    uint col = idx % pc.shardDModel;

    int tokenId = tokenIds[tokenPos];
    if (tokenId >= 0 && uint(tokenId) < pc.vocabSize)
    {
        outEmb[idx] = weightTable[uint(tokenId) * pc.shardDModel + col];
    }
    else
    {
        outEmb[idx] = ScalarType(0.0f);
    }
}

// Обратный проход: каждый поток отвечает за 1 столбец (col) и проходит по всем токенам
// Это полностью исключает гонки потоков и атомарные операции!
[shader("compute")]
[numthreads(256, 1, 1)]
void embedding_backward(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<int> tokenIds,          // [totalTokens]
    StructuredBuffer<ScalarType> gradOut,    // [totalTokens, shardDModel]
    RWStructuredBuffer<ScalarType> gradWeight) // [vocabSize, shardDModel] (предварительно обнулён)
{
    uint col = tid.x;
    if (col >= pc.shardDModel) return;

    for (uint t = 0; t < pc.totalTokens; t++)
    {
        int tokenId = tokenIds[t];
        if (tokenId >= 0 && uint(tokenId) < pc.vocabSize)
        {
            uint wIdx = uint(tokenId) * pc.shardDModel + col;
            float cur = float(gradWeight[wIdx]);
            float g = float(gradOut[t * pc.shardDModel + col]);
            gradWeight[wIdx] = ScalarType(cur + g);
        }
    }
}
