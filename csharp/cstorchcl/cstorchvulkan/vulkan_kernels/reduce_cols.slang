// reduce_cols.slang
#ifdef USE_FP16
typedef half ScalarType;
#else
typedef float ScalarType;
#endif

struct PushConstants
{
    uint numRows;
    uint shardCols;
};

[vk::push_constant]
PushConstants pc;

[shader("compute")]
[numthreads(256, 1, 1)]
void reduce_cols_sum(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<ScalarType> matrixBuf,
    RWStructuredBuffer<ScalarType> outVecBuf)
{
    uint col = tid.x;
    if (col >= pc.shardCols) return;

    float sum = 0.0f;
    for (uint r = 0; r < pc.numRows; r++)
    {
        sum += float(matrixBuf[r * pc.shardCols + col]);
    }

    outVecBuf[col] = ScalarType(sum);
}
