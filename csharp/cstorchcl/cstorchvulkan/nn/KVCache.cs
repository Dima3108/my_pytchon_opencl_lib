using System;
using System.Linq;
using System.Runtime.InteropServices;
using cstorchvk.compiler;
using cstorchvk.core;

namespace cstorchvk.nn
{
    /// <summary>
    /// Хранит кэш ключей (K) и значений (V) для всех слоёв модели, распределённый по головам между GPU.
    /// </summary>
    public class KVCache : IDisposable
    {
        public int NumLayers { get; }
        public int MaxSeqLen { get; }
        public int CurrentSeqLen { get; private set; }

        public VirtualBuffer[] Keys { get; }
        public VirtualBuffer[] Values { get; }

        public KVCache(VirtualDevice device, int numLayers, int totalHeads, int maxSeqLen, int headDim, string cacheId = "kv_cache")
        {
            NumLayers = numLayers;
            MaxSeqLen = maxSeqLen;
            CurrentSeqLen = 0;

            Keys = new VirtualBuffer[numLayers];
            Values = new VirtualBuffer[numLayers];

            long totalElements = (long)totalHeads * maxSeqLen * headDim;
            int elemBytes = device.DefaultDataType == DataType.Float16 ? 2 : 4;

            for (int l = 0; l < numLayers; l++)
            {
                Keys[l] = device.CreateUniverseBuffer($"{cacheId}.layer{l}.k", totalElements, elemBytes, MemoryAccess.DeviceOnly);
                Values[l] = device.CreateUniverseBuffer($"{cacheId}.layer{l}.v", totalElements, elemBytes, MemoryAccess.DeviceOnly);
            }
        }

        public void Advance(int tokensAdded) => CurrentSeqLen += tokensAdded;
        public void Reset() => CurrentSeqLen = 0;

        public void Dispose()
        {
            // Буферы управляются кэшем VirtualDevice
        }
    }
}
