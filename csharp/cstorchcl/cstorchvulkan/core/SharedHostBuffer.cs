using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Silk.NET.Vulkan;

namespace cstorchvk.core
{
    /// <summary>
    /// Общий буфер в системной памяти (Host-Imported), доступный одновременно всем GPU в VirtualDevice
    /// для межкартового обмена и редукции без копирования на CPU.
    /// </summary>
    public unsafe class SharedHostBuffer : IDisposable
    {
        private readonly Vk _vk;
        private readonly Device[] _devices;
        private readonly void* _alignedHostPtr;

        public string BufferId { get; }
        public long CapacityBytes { get; }
        public Silk.NET.Vulkan.Buffer[] DeviceBuffers { get; }
        public DeviceMemory[] DeviceMemories { get; }

        public SharedHostBuffer(
            Vk vk,
            Device[] devices,
            GpuDeviceInfo[] gpuInfos,
            string bufferId,
            long sizeBytes)
        {
            _vk = vk;
            _devices = devices;
            BufferId = bufferId;

            // Выравниваем размер вверх до кратного 4096 байт (стандартный размер страницы памяти)
            const nuint alignment = 4096;
            nuint alignedSize = (nuint)((sizeBytes + 4095) & ~4095L);
            CapacityBytes = (long)alignedSize;

            // Выделяем выровненный блок памяти в RAM и обнуляем его
            _alignedHostPtr = NativeMemory.AlignedAlloc(alignedSize, alignment);
            NativeMemory.Clear(_alignedHostPtr, alignedSize);

            int n = devices.Length;
            DeviceBuffers = new Silk.NET.Vulkan.Buffer[n];
            DeviceMemories = new DeviceMemory[n];

            for (int i = 0; i < n; i++)
            {
                ImportHostPointerToDevice(i, gpuInfos[i], alignedSize);
            }
        }

        private void ImportHostPointerToDevice(int devIdx, GpuDeviceInfo gpuInfo, nuint alignedSize)
        {
            Device dev = _devices[devIdx];

            // 1. Указываем, что буфер будет использовать внешнюю память хоста
            var extBufInfo = new ExternalMemoryBufferCreateInfo
            {
                SType = StructureType.ExternalMemoryBufferCreateInfo,
                HandleTypes = ExternalMemoryHandleTypeFlags.HostAllocationBitExt
            };

            var bufferInfo = new BufferCreateInfo
            {
                SType = StructureType.BufferCreateInfo,
                Size = alignedSize,
                Usage = BufferUsageFlags.StorageBufferBit | BufferUsageFlags.TransferSrcBit | BufferUsageFlags.TransferDstBit,
                SharingMode = SharingMode.Exclusive,
                PNext = &extBufInfo
            };

            if (_vk.CreateBuffer(dev, &bufferInfo, null, out DeviceBuffers[devIdx]) != Result.Success)
                throw new InvalidOperationException($"Ошибка создания External Buffer на GPU #{devIdx}");

            _vk.GetBufferMemoryRequirements(dev, DeviceBuffers[devIdx], out var memReqs);

            // 2. Настраиваем импорт нативного указателя _alignedHostPtr в память GPU
            var importInfo = new ImportMemoryHostPointerInfoEXT
            {
                SType = StructureType.ImportMemoryHostPointerInfoExt,
                HandleType = ExternalMemoryHandleTypeFlags.HostAllocationBitExt,
                PHostPointer = _alignedHostPtr
            };

            // Ищем тип памяти HostVisible | HostCoherent, поддерживаемый для импорта
            uint memTypeIdx = FindHostCoherentMemoryType(gpuInfo.PhysicalDevice, memReqs.MemoryTypeBits);

            var allocInfo = new MemoryAllocateInfo
            {
                SType = StructureType.MemoryAllocateInfo,
                AllocationSize = alignedSize,
                MemoryTypeIndex = memTypeIdx,
                PNext = &importInfo
            };

            if (_vk.AllocateMemory(dev, &allocInfo, null, out DeviceMemories[devIdx]) != Result.Success)
                throw new InvalidOperationException($"Ошибка импорта Host Memory на GPU #{devIdx}");

            _vk.BindBufferMemory(dev, DeviceBuffers[devIdx], DeviceMemories[devIdx], 0);
        }

        private uint FindHostCoherentMemoryType(PhysicalDevice physDev, uint typeFilter)
        {
            _vk.GetPhysicalDeviceMemoryProperties(physDev, out var memProps);
            var required = MemoryPropertyFlags.HostVisibleBit | MemoryPropertyFlags.HostCoherentBit;

            for (uint i = 0; i < memProps.MemoryTypeCount; i++)
            {
                if ((typeFilter & (1 << (int)i)) != 0 &&
                    (memProps.MemoryTypes[(int)i].PropertyFlags & required) == required)
                {
                    return i;
                }
            }
            throw new InvalidOperationException("Не найден HostCoherent тип памяти для импорта указателя.");
        }

        public void Dispose()
        {
            for (int i = 0; i < _devices.Length; i++)
            {
                _vk.DestroyBuffer(_devices[i], DeviceBuffers[i], null);
                _vk.FreeMemory(_devices[i], DeviceMemories[i], null);
            }

            if (_alignedHostPtr != null)
            {
                NativeMemory.AlignedFree(_alignedHostPtr);
            }
        }
    }
}
