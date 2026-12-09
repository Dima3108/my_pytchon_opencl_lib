// scaled_embedding.slang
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
    float scale;        // sqrt(totalDModel)
};

[vk::push_constant]
PushConstants pc;

[shader("compute")]
[numthreads(256, 1, 1)]
void scaled_embedding_forward(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<int> tokenIds,
    StructuredBuffer<ScalarType> weightTable,
    RWStructuredBuffer<ScalarType> outEmb)
{
    uint idx = tid.x;
    uint totalElems = pc.totalTokens * pc.shardDModel;
    if (idx >= totalElems) return;

    uint tokenPos = idx / pc.shardDModel;
    uint col = idx % pc.shardDModel;

    int tokenId = tokenIds[tokenPos];
    if (tokenId >= 0 && uint(tokenId) < pc.vocabSize)
    {
        float val = float(weightTable[uint(tokenId) * pc.shardDModel + col]);
        outEmb[idx] = ScalarType(val * pc.scale);
    }
    else
    {
        outEmb[idx] = ScalarType(0.0f);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void scaled_embedding_backward(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<int> tokenIds,
    StructuredBuffer<ScalarType> gradOut,
    RWStructuredBuffer<ScalarType> gradWeight)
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
            float g = float(gradOut[t * pc.shardDModel + col]) * pc.scale;
            gradWeight[wIdx] = ScalarType(cur + g);
        }
    }
}
