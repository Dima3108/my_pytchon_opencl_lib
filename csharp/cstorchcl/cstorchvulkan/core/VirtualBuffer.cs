using System;
using System.Collections.Generic;
using System.Text;

using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Silk.NET.Vulkan;

namespace cstorchvk.core
{
    public enum DataType
    {
        Float32,
        Float16
    }

    public enum MemoryAccess
    {
        DeviceOnly,     // Аналог VRAM (максимальная скорость для GPU)
        HostVisible,    // Доступно для записи/чтения с CPU (Staging / Unified)
        ReadOnly
    }

    public struct GpuDeviceInfo
    {
        public PhysicalDevice PhysicalDevice;
        public string Name;
        public uint VendorId;
        public PhysicalDeviceType DeviceType;
        public uint ComputeQueueFamilyIndex;
        public bool SupportsFloat16;
    }

    /// <summary>
    /// Логический буфер, распределенный по нескольким физическим GPU.
    /// </summary>
    public class VirtualBuffer
    {
        public string BufferId { get; }
        public long TotalSizeBytes { get; private set; }
        public long CapacityBytes { get; private set; }

        // Массив реальных буферов и памяти (индекс соответствует индексу GPU в VirtualDevice)
        public Silk.NET.Vulkan.Buffer[] DeviceBuffers { get; }
        public DeviceMemory[] DeviceMemories { get; }
        public long[] ShardSizesBytes { get; }
        public long[] ShardElementCounts { get; }

        public VirtualBuffer(string id, int deviceCount)
        {
            BufferId = id;
            DeviceBuffers = new Silk.NET.Vulkan.Buffer[deviceCount];
            DeviceMemories = new DeviceMemory[deviceCount];
            ShardSizesBytes = new long[deviceCount];
            ShardElementCounts = new long[deviceCount];
        }

        public void UpdateSizeMetadata(long totalBytes, long[] shardBytes, long[] shardElements)
        {
            TotalSizeBytes = totalBytes;
            if (totalBytes > CapacityBytes) CapacityBytes = totalBytes;
            Array.Copy(shardBytes, ShardSizesBytes, shardBytes.Length);
            Array.Copy(shardElements, ShardElementCounts, shardElements.Length);
        }
    }
}

