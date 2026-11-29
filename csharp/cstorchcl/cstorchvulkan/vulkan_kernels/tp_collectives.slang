// tp_collectives.slang

struct PushConstants
{
    uint numRows;       // Batch * M (количество строк в матрице)
    uint totalCols;     // Полное число столбцов K (сумма по всем GPU)
    uint shardCols;     // Число столбцов на ЭТОМ GPU
    uint colOffset;     // Смещение столбцов ЭТОГО GPU в полной матрице
    uint deviceIndex;   // Индекс ЭТОГО GPU (0..N-1)
    uint deviceCount;   // Общее число GPU (N)
};

[vk::push_constant]
PushConstants pc;

// ============================================================================
// 1. ALL-GATHER: Сборка разрезанной матрицы [numRows, shardCols] -> [numRows, totalCols]
// ============================================================================

// Этап 1: Каждый GPU кладет свои столбцы на правильные места в общий буфер
[shader("compute")]
[numthreads(256, 1, 1)]
void all_gather_scatter_to_shared<T : __BuiltinFloatingPointType>(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<T> localShard,      // [numRows, shardCols]
    RWStructuredBuffer<T> sharedFull)    // [numRows, totalCols]
{
    uint idx = tid.x;
    uint totalShardElems = pc.numRows * pc.shardCols;
    if (idx >= totalShardElems) return;

    uint row = idx / pc.shardCols;
    uint localCol = idx % pc.shardCols;
    uint globalCol = pc.colOffset + localCol;

    sharedFull[row * pc.totalCols + globalCol] = localShard[idx];
}

// Этап 2: После барьера каждый GPU копирует полную матрицу из общего буфера к себе в VRAM
[shader("compute")]
[numthreads(256, 1, 1)]
void all_gather_copy_from_shared<T : __BuiltinFloatingPointType>(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<T> sharedFull,      // [numRows, totalCols]
    RWStructuredBuffer<T> localFull)     // [numRows, totalCols]
{
    uint idx = tid.x;
    uint totalElems = pc.numRows * pc.totalCols;
    if (idx >= totalElems) return;

    localFull[idx] = sharedFull[idx];
}

// ============================================================================
// 2. ALL-REDUCE + SCATTER: Суммирование [N, numRows, totalCols] -> [numRows, shardCols]
// ============================================================================

// Этап 1: Каждый GPU записывает свою полную частичную матрицу в свой слот общего буфера
[shader("compute")]
[numthreads(256, 1, 1)]
void reduce_scatter_write_shared<T : __BuiltinFloatingPointType>(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<T> localPartialFull, // [numRows, totalCols]
    RWStructuredBuffer<T> sharedAllSlots) // [deviceCount, numRows, totalCols]
{
    uint idx = tid.x;
    uint matrixElems = pc.numRows * pc.totalCols;
    if (idx >= matrixElems) return;

    uint slotOffset = pc.deviceIndex * matrixElems;
    sharedAllSlots[slotOffset + idx] = localPartialFull[idx];
}

// Этап 2: Каждый GPU суммирует по всем картам ТОЛЬКО свои столбцы и сохраняет к себе
[shader("compute")]
[numthreads(256, 1, 1)]
void reduce_scatter_sum_shard<T : __BuiltinFloatingPointType>(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<T> sharedAllSlots,   // [deviceCount, numRows, totalCols]
    RWStructuredBuffer<T> localReducedShard) // [numRows, shardCols]
{
    uint idx = tid.x;
    uint totalShardElems = pc.numRows * pc.shardCols;
    if (idx >= totalShardElems) return;

    uint row = idx / pc.shardCols;
    uint localCol = idx % pc.shardCols;
    uint globalCol = pc.colOffset + localCol;

    uint matrixElems = pc.numRows * pc.totalCols;
    uint elemOffsetInMatrix = row * pc.totalCols + globalCol;

    // Суммируем в FP32 для защиты от переполнения на Float16
    float sum = 0.0f;
    for (uint d = 0; d < pc.deviceCount; d++)
    {
        sum += __realCast<float>(sharedAllSlots[d * matrixElems + elemOffsetInMatrix]);
    }

    localReducedShard[idx] = T(sum);
}
