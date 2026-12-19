using cstorchvk.compiler;
using Silk.NET.Vulkan;
using System.Runtime.InteropServices;

namespace cstorchvk.core
{
    public unsafe class VirtualDevice : IDisposable
    {
        private readonly Vk _vk;
        private readonly List<GpuDeviceInfo> _gpuInfos;
        private readonly Device[] _logicalDevices;
        private readonly Queue[] _computeQueues;
        private readonly CommandPool[] _commandPools;

        // Кэш виртуальных буферов (аналог OpenCLBufferManager)
        private readonly Dictionary<string, VirtualBuffer> _bufferCache = new();

        public DataType DefaultDataType { get; }
        public int DeviceCount => _logicalDevices.Length;

        public VirtualDevice(Vk vk, List<GpuDeviceInfo> selectedGpus, DataType dataType = DataType.Float32)
        {
            if (selectedGpus == null || selectedGpus.Count == 0)
                throw new ArgumentException("Необходимо выбрать хотя бы одно устройство.");

            _vk = vk;
            _gpuInfos = selectedGpus;
            DefaultDataType = dataType;

            int n = selectedGpus.Count;
            _logicalDevices = new Device[n];
            _computeQueues = new Queue[n];
            _commandPools = new CommandPool[n];
            _descriptorPools = new DescriptorPool[n]; // <-- Добавить эту строку
            _computeFences = new Fence[n];           // <-- Добавить эту строку
            for (int i = 0; i < n; i++)
            {
                InitializeLogicalDevice(i, selectedGpus[i]);
            }
        }

        private void InitializeLogicalDevice(int index, GpuDeviceInfo info)
        {
            float queuePriority = 1.0f;
            var queueCreateInfo = new DeviceQueueCreateInfo
            {
                SType = StructureType.DeviceQueueCreateInfo,
                QueueFamilyIndex = info.ComputeQueueFamilyIndex,
                QueueCount = 1,
                PQueuePriorities = &queuePriority
            };

            // Включаем поддержку Float16 на уровне логического устройства, если требуется
            var float16Features = new PhysicalDeviceShaderFloat16Int8Features
            {
                SType = StructureType.PhysicalDeviceShaderFloat16Int8Features,
                ShaderFloat16 = DefaultDataType == DataType.Float16
            };

            // В методе InitializeLogicalDevice класса VirtualDevice:
            byte* extName = (byte*)Marshal.StringToHGlobalAnsi("VK_EXT_external_memory_host");
            try
            {
                var deviceCreateInfo = new DeviceCreateInfo
                {
                    SType = StructureType.DeviceCreateInfo,
                    QueueCreateInfoCount = 1,
                    PQueueCreateInfos = &queueCreateInfo,
                    EnabledExtensionCount = 1,
                    PpEnabledExtensionNames = &extName,
                    PNext = DefaultDataType == DataType.Float16 ? &float16Features : null
                };

                if (_vk.CreateDevice(info.PhysicalDevice, &deviceCreateInfo, null, out _logicalDevices[index]) != Result.Success)
                    throw new InvalidOperationException($"Не удалось создать логическое устройство для {info.Name}");

            }
            finally
            {
                Marshal.FreeHGlobal((IntPtr)extName);
            }


            

            _vk.GetDeviceQueue(_logicalDevices[index], info.ComputeQueueFamilyIndex, 0, out _computeQueues[index]);

            var poolInfo = new CommandPoolCreateInfo
            {
                SType = StructureType.CommandPoolCreateInfo,
                QueueFamilyIndex = info.ComputeQueueFamilyIndex,
                Flags = CommandPoolCreateFlags.ResetCommandBufferBit
            };
            _vk.CreateCommandPool(_logicalDevices[index], &poolInfo, null, out _commandPools[index]);
            // Добавьте в конец метода InitializeLogicalDevice(int index, GpuDeviceInfo info):
            var poolSize = new DescriptorPoolSize
            {
                Type = DescriptorType.StorageBuffer,
                DescriptorCount = 4096 // Запас слотов под одновременные вызовы
            };

            var descPoolInfo = new DescriptorPoolCreateInfo
            {
                SType = StructureType.DescriptorPoolCreateInfo,
                Flags = DescriptorPoolCreateFlags.FreeDescriptorSetBit,
                MaxSets = 1024,
                PoolSizeCount = 1,
                PPoolSizes = &poolSize
            };
            _vk.CreateDescriptorPool(_logicalDevices[index], &descPoolInfo, null, out _descriptorPools[index]);

            var fenceInfo = new FenceCreateInfo { SType = StructureType.FenceCreateInfo };
            _vk.CreateFence(_logicalDevices[index], &fenceInfo, null, out _computeFences[index]);

        }

        // --- Методы создания типизированных буферов ---

        public VirtualBuffer CreateFloatBuffer(string bufferId, long count, MemoryAccess access, IntPtr hostPtr = default)
        {
            int elementSize = DefaultDataType == DataType.Float16 ? 2 : 4; // Half = 2 байта, float = 4 байта
            return CreateUniverseBuffer(bufferId, count, elementSize, access, hostPtr);
        }

        public VirtualBuffer CreateIntBuffer(string bufferId, long count, MemoryAccess access, IntPtr hostPtr = default)
        {
            return CreateUniverseBuffer(bufferId, count, sizeof(int), access, hostPtr);
        }

        public VirtualBuffer CreateBoolBuffer(string bufferId, long count, MemoryAccess access, IntPtr hostPtr = default)
        {
            // В GLSL/SPIR-V стандартный bool в буферах (std430) занимает 4 байта (uint)
            return CreateUniverseBuffer(bufferId, count, sizeof(uint), access, hostPtr);
        }

        /// <summary>
        /// Универсальный метод создания/получения из кэша шардированного буфера.
        /// </summary>
        public VirtualBuffer CreateUniverseBuffer(string bufferId, long elementCount, int elementSizeBytes, MemoryAccess access, IntPtr hostPtr = default)
        {
            long totalBytes = elementCount * elementSizeBytes;

            // 1. Проверяем кэш: если буфер существует и его вместимость >= требуемой
            if (_bufferCache.TryGetValue(bufferId, out var cachedBuffer))
            {
                if (cachedBuffer.CapacityBytes >= totalBytes)
                {
                    CalculateShards(elementCount, elementSizeBytes, out var shardBytes, out var shardElems);
                    cachedBuffer.UpdateSizeMetadata(totalBytes, shardBytes, shardElems);
                    if (hostPtr != IntPtr.Zero) UploadToShards(cachedBuffer, hostPtr);
                    return cachedBuffer;
                }
                else
                {
                    // Если старый буфер мал — освобождаем его перед пересозданием
                    DestroyBufferResources(cachedBuffer);
                }
            }

            // 2. Вычисляем распределение по устройствам [0..N-1) и N-1
            CalculateShards(elementCount, elementSizeBytes, out long[] shardSizesBytes, out long[] shardElements);

            var vBuffer = new VirtualBuffer(bufferId, DeviceCount);
            vBuffer.UpdateSizeMetadata(totalBytes, shardSizesBytes, shardElements);

            // 3. Аллоцируем реальные VkBuffer на каждом устройстве
            for (int i = 0; i < DeviceCount; i++)
            {
                // Защита от создания буфера размером 0 байт в Vulkan (если элементов меньше чем GPU)
                long allocSize = Math.Max(4, shardSizesBytes[i]);

                var bufferInfo = new BufferCreateInfo
                {
                    SType = StructureType.BufferCreateInfo,
                    Size = (ulong)allocSize,
                    Usage = BufferUsageFlags.StorageBufferBit | BufferUsageFlags.TransferSrcBit | BufferUsageFlags.TransferDstBit,
                    SharingMode = SharingMode.Exclusive
                };

                _vk.CreateBuffer(_logicalDevices[i], &bufferInfo, null, out vBuffer.DeviceBuffers[i]);
                _vk.GetBufferMemoryRequirements(_logicalDevices[i], vBuffer.DeviceBuffers[i], out var memReqs);

                var memFlags = access == MemoryAccess.HostVisible
                    ? MemoryPropertyFlags.HostVisibleBit | MemoryPropertyFlags.HostCoherentBit
                    : MemoryPropertyFlags.DeviceLocalBit;

                var allocInfo = new MemoryAllocateInfo
                {
                    SType = StructureType.MemoryAllocateInfo,
                    AllocationSize = memReqs.Size,
                    MemoryTypeIndex = FindMemoryType(_gpuInfos[i].PhysicalDevice, memReqs.MemoryTypeBits, memFlags)
                };

                var res = _vk.AllocateMemory(_logicalDevices[i], &allocInfo, null, out vBuffer.DeviceMemories[i]);

                // Если VRAM (DeviceLocal) заполнена или фрагментирована — делаем Fallback в системную RAM (HostVisible)
                if (res == Result.ErrorOutOfDeviceMemory && access == MemoryAccess.DeviceOnly)
                {
                    var fallbackFlags = MemoryPropertyFlags.HostVisibleBit | MemoryPropertyFlags.HostCoherentBit;
                    allocInfo.MemoryTypeIndex = FindMemoryType(_gpuInfos[i].PhysicalDevice, memReqs.MemoryTypeBits, fallbackFlags);
                    res = _vk.AllocateMemory(_logicalDevices[i], &allocInfo, null, out vBuffer.DeviceMemories[i]);
                }

                if (res != Result.Success)
                {
                    // Обязательно уничтожаем созданный выше VkBuffer, чтобы он не утек!
                    _vk.DestroyBuffer(_logicalDevices[i], vBuffer.DeviceBuffers[i], null);
                    vBuffer.DeviceBuffers[i] = default;
                    throw new OutOfMemoryException($"[{nameof(CreateUniverseBuffer)}] Не удалось выделить {memReqs.Size} байт на GPU #{i}: {res}");
                }

                res = _vk.BindBufferMemory(_logicalDevices[i], vBuffer.DeviceBuffers[i], vBuffer.DeviceMemories[i], 0);
                if (res != Result.Success)
                {
                    throw new InvalidOperationException($"[{nameof(CreateUniverseBuffer)}] Ошибка BindBufferMemory на GPU #{i}: {res}");
                }

            }

            _bufferCache[bufferId] = vBuffer;

            if (hostPtr != IntPtr.Zero)
            {
                UploadToShards(vBuffer, hostPtr);
            }

            return vBuffer;
        }

        private void CalculateShards(long totalElements, int elementSizeBytes, out long[] shardBytes, out long[] shardElements)
        {
            int n = DeviceCount;
            shardBytes = new long[n];
            shardElements = new long[n];

            long baseElements = totalElements / n; // Округление в меньшую сторону

            for (int i = 0; i < n - 1; i++)
            {
                shardElements[i] = baseElements;
                shardBytes[i] = baseElements * elementSizeBytes;
            }

            // Последнее (N-1) устройство забирает остаток
            long remainingElements = totalElements - (baseElements * (n - 1));
            shardElements[n - 1] = remainingElements;
            shardBytes[n - 1] = remainingElements * elementSizeBytes;
        }

        private void UploadToShards(VirtualBuffer vBuffer, IntPtr hostPtr)
        {
            // Используем Staging-буфер и vkCmdCopyBuffer, так как тензоры лежат в DeviceLocal (VRAM)
            UploadBuffer(vBuffer, hostPtr, vBuffer.TotalSizeBytes);
        }


        private uint FindMemoryType(PhysicalDevice physDev, uint typeFilter, MemoryPropertyFlags properties)
        {
            _vk.GetPhysicalDeviceMemoryProperties(physDev, out var memProps);
            for (uint i = 0; i < memProps.MemoryTypeCount; i++)
            {
                if ((typeFilter & (1 << (int)i)) != 0 && (memProps.MemoryTypes[(int)i].PropertyFlags & properties) == properties)
                    return i;
            }
            throw new InvalidOperationException("Не найден подходящий тип памяти GPU.");
        }

        private void DestroyBufferResources(VirtualBuffer vBuffer)
        {
            for (int i = 0; i < DeviceCount; i++)
            {
                _vk.DestroyBuffer(_logicalDevices[i], vBuffer.DeviceBuffers[i], null);
               
_vk.FreeMemory(_logicalDevices[i], vBuffer.DeviceMemories[i], null);
            }
        }
        public void Dispose()
        {
            foreach (var buf in _bufferCache.Values) DestroyBufferResources(buf);
            _bufferCache.Clear();
            for (int i = 0; i < DeviceCount; i++)
            {
                _vk.DestroyCommandPool(_logicalDevices[i], _commandPools[i], null);
                _vk.DestroyDevice(_logicalDevices[i], null);
            }
        }
        // Добавьте эти методы в класс VirtualDevice
        public void UploadBuffer(VirtualBuffer vBuffer, IntPtr hostPtr, long totalBytes)
        {
            if (hostPtr == IntPtr.Zero) throw new ArgumentNullException(nameof(hostPtr));
            if (totalBytes > vBuffer.CapacityBytes)
                throw new ArgumentException("Размер данных превышает вместимость буфера.");

            long currentByteOffset = 0;

            for (int i = 0; i < DeviceCount; i++)
            {
                long shardBytes = vBuffer.ShardSizesBytes[i];
                if (shardBytes <= 0) continue;

                // 1. Создаем временный Staging-буфер в HostVisible памяти
                CreateRawBuffer(i, shardBytes, BufferUsageFlags.TransferSrcBit,
                    MemoryPropertyFlags.HostVisibleBit | MemoryPropertyFlags.HostCoherentBit,
                    out var stagingBuf, out var stagingMem);

                // 2. Копируем кусок данных из RAM в Staging-буфер
                void* mapped;
                _vk.MapMemory(_logicalDevices[i], stagingMem, 0, (ulong)shardBytes, 0, &mapped);
                System.Buffer.MemoryCopy((void*)(hostPtr + (nint)currentByteOffset), mapped, shardBytes, shardBytes);
                _vk.UnmapMemory(_logicalDevices[i], stagingMem);

                // 3. Копируем из Staging-буфера в быструю VRAM (DeviceLocal) через очередь команд
                ExecuteSingleTimeCopy(i, stagingBuf, vBuffer.DeviceBuffers[i], shardBytes);

                // 4. Освобождаем Staging-ресурсы
                _vk.DestroyBuffer(_logicalDevices[i], stagingBuf, null);
                _vk.FreeMemory(_logicalDevices[i], stagingMem, null);

                currentByteOffset += shardBytes;
            }
        }

        public void DownloadBuffer(VirtualBuffer vBuffer, IntPtr hostPtr, long totalBytes)
        {
            if (hostPtr == IntPtr.Zero) throw new ArgumentNullException(nameof(hostPtr));
            long currentByteOffset = 0;

            for (int i = 0; i < DeviceCount; i++)
            {
                long shardBytes = vBuffer.ShardSizesBytes[i];
                if (shardBytes <= 0) continue;

                // 1. Создаем Staging-буфер для чтения
                CreateRawBuffer(i, shardBytes, BufferUsageFlags.TransferDstBit,
                    MemoryPropertyFlags.HostVisibleBit | MemoryPropertyFlags.HostCoherentBit,
                    out var stagingBuf, out var stagingMem);

                // 2. Копируем из VRAM (DeviceLocal) в Staging-буфер
                ExecuteSingleTimeCopy(i, vBuffer.DeviceBuffers[i], stagingBuf, shardBytes);

                // 3. Читаем из Staging-буфера в RAM (hostArray)
                void* mapped;
                _vk.MapMemory(_logicalDevices[i], stagingMem, 0, (ulong)shardBytes, 0, &mapped);
                System.Buffer.MemoryCopy(mapped, (void*)(hostPtr + (nint)currentByteOffset), shardBytes, shardBytes);
                _vk.UnmapMemory(_logicalDevices[i], stagingMem);

                // 4. Очистка
                _vk.DestroyBuffer(_logicalDevices[i], stagingBuf, null);
                _vk.FreeMemory(_logicalDevices[i], stagingMem, null);

                currentByteOffset += shardBytes;
            }
        }

        private void CreateRawBuffer(int devIndex, long size, BufferUsageFlags usage, MemoryPropertyFlags memFlags,
            out Silk.NET.Vulkan.Buffer buffer, out DeviceMemory memory)
        {
            var bufferInfo = new BufferCreateInfo
            {
                SType = StructureType.BufferCreateInfo,
                Size = (ulong)size,
                Usage = usage,
                SharingMode = SharingMode.Exclusive
            };
            _vk.CreateBuffer(_logicalDevices[devIndex], &bufferInfo, null, out buffer);
            _vk.GetBufferMemoryRequirements(_logicalDevices[devIndex], buffer, out var memReqs);

            var allocInfo = new MemoryAllocateInfo
            {
                SType = StructureType.MemoryAllocateInfo,
                AllocationSize = memReqs.Size,
                MemoryTypeIndex = FindMemoryType(_gpuInfos[devIndex].PhysicalDevice, memReqs.MemoryTypeBits, memFlags)
            };
          var res=  _vk.AllocateMemory(_logicalDevices[devIndex], &allocInfo, null, out memory);
            if (res != Result.Success)
            {
                throw new OutOfMemoryException($"[{nameof(CreateRawBuffer)}] ошщибка при алокации памяти {res}");
            }
           res= _vk.BindBufferMemory(_logicalDevices[devIndex], buffer, memory, 0);
            if (res != Result.Success)
            {
                throw new OutOfMemoryException($"[{nameof(CreateRawBuffer)}] ошщибка при закрепление памяти {res}");
            }
        }

        private void ExecuteSingleTimeCopy(int devIndex, Silk.NET.Vulkan.Buffer src, Silk.NET.Vulkan.Buffer dst, long size)
        {
            var allocInfo = new CommandBufferAllocateInfo
            {
                SType = StructureType.CommandBufferAllocateInfo,
                Level = CommandBufferLevel.Primary,
                CommandPool = _commandPools[devIndex],
                CommandBufferCount = 1
            };
            _vk.AllocateCommandBuffers(_logicalDevices[devIndex], &allocInfo, out var cmdBuf);

            var beginInfo = new CommandBufferBeginInfo
            {
                SType = StructureType.CommandBufferBeginInfo,
                Flags = CommandBufferUsageFlags.OneTimeSubmitBit
            };
            _vk.BeginCommandBuffer(cmdBuf, &beginInfo);

            var copyRegion = new BufferCopy { Size = (ulong)size };
            _vk.CmdCopyBuffer(cmdBuf, src, dst, 1, &copyRegion);

            _vk.EndCommandBuffer(cmdBuf);

            var submitInfo = new SubmitInfo
            {
                SType = StructureType.SubmitInfo,
                CommandBufferCount = 1,
                PCommandBuffers = &cmdBuf
            };

            // Отправляем и ждем завершения (аналог queue.Finish() для трансфера)
            _vk.QueueSubmit(_computeQueues[devIndex], 1, &submitInfo, default);
            _vk.QueueWaitIdle(_computeQueues[devIndex]);

            _vk.FreeCommandBuffers(_logicalDevices[devIndex], _commandPools[devIndex], 1, &cmdBuf);
        }
        // Добавьте эти методы в класс VirtualDevice

        /// <summary>
        /// Запускает Compute-ядро на всех GPU, привязывая массив локальных буферов (bindings 0..K-1)
        /// и один общий межкартовый буфер SharedHostBuffer (binding K).
        /// </summary>
        public unsafe void DispatchWithShared(
            VulkanKernel kernel,
            VirtualBuffer[] deviceBuffers,
            SharedHostBuffer sharedBuffer,
            Func<int, (uint x, uint y, uint z)> getWorkGroups,
            Action<int, IntPtr>? getPushConstants = null,
            uint pushConstantSize = 0)
        {
            if (sharedBuffer == null) throw new ArgumentNullException(nameof(sharedBuffer));

            DispatchInternal(
                kernel,
                devIdx =>
                {
                    var list = new (Silk.NET.Vulkan.Buffer buf, long size)[deviceBuffers.Length + 1];
                    for (int b = 0; b < deviceBuffers.Length; b++)
                    {
                        list[b] = (deviceBuffers[b].DeviceBuffers[devIdx], deviceBuffers[b].ShardSizesBytes[devIdx]);
                    }
                    // Последний слот (binding = deviceBuffers.Length) занимает общий буфер
                    list[^1] = (sharedBuffer.DeviceBuffers[devIdx], sharedBuffer.CapacityBytes);
                    return list;
                },
                getWorkGroups,
                getPushConstants,
                pushConstantSize
            );
        }

        /// <summary>
        /// Обновленный метод Dispatch для локальных буферов (переиспользует DispatchInternal).
        /// </summary>
        public unsafe void Dispatch(
            VulkanKernel kernel,
            VirtualBuffer[] buffers,
            Func<int, (uint x, uint y, uint z)> getWorkGroups,
            Action<int, IntPtr>? getPushConstants = null,
            uint pushConstantSize = 0)
        {
            DispatchInternal(
                kernel,
                devIdx =>
                {
                    var list = new (Silk.NET.Vulkan.Buffer buf, long size)[buffers.Length];
                    for (int b = 0; b < buffers.Length; b++)
                    {
                        list[b] = (buffers[b].DeviceBuffers[devIdx], buffers[b].ShardSizesBytes[devIdx]);
                    }
                    return list;
                },
                getWorkGroups,
                getPushConstants,
                pushConstantSize
            );
        }

        private unsafe void DispatchInternal(
            VulkanKernel kernel,
            Func<int, (Silk.NET.Vulkan.Buffer buf, long size)[]> getBindingsForDevice,
            Func<int, (uint x, uint y, uint z)> getWorkGroups,
            Action<int, IntPtr>? getPushConstants,
            uint pushConstantSize)
        {
            int n = DeviceCount;
            var allocatedSets = new DescriptorSet[n];
            var cmdBuffers = new CommandBuffer[n];

            byte* pushDataPtr = stackalloc byte[4096];

            for (int i = 0; i < n; i++)
            {
                var (gx, gy, gz) = getWorkGroups(i);
                if (gx == 0 || gy == 0 || gz == 0) continue;

                Device dev = _logicalDevices[i];
                var devBindings = getBindingsForDevice(i);
                if (devBindings.Length != kernel.BindingCount)
                    throw new InvalidOperationException(
                        $"[{nameof(DispatchInternal)}]Ядро '{kernel.Name}' ожидает {kernel.BindingCount} буферов, но передано {devBindings.Length}.");

                // 1. Выделяем DescriptorSet
                fixed (DescriptorSetLayout* pLayout = &kernel.DescriptorSetLayouts[i])
                {
                    var allocSetInfo = new DescriptorSetAllocateInfo
                    {
                        SType = StructureType.DescriptorSetAllocateInfo,
                        DescriptorPool = _descriptorPools[i],
                        DescriptorSetCount = 1,
                        PSetLayouts = pLayout
                    };
                    _vk.AllocateDescriptorSets(dev, &allocSetInfo, out allocatedSets[i]);
                }

                // 2. Привязываем все буферы (локальные + общий) к слотам шейдера
                var bufferInfos = stackalloc DescriptorBufferInfo[devBindings.Length];
                var writes = stackalloc WriteDescriptorSet[devBindings.Length];

                for (int b = 0; b < devBindings.Length; b++)
                {
                    bufferInfos[b] = new DescriptorBufferInfo
                    {
                        Buffer = devBindings[b].buf,
                        Offset = 0,
                        Range = (ulong)Math.Max(4, devBindings[b].size)
                    };

                    writes[b] = new WriteDescriptorSet
                    {
                        SType = StructureType.WriteDescriptorSet,
                        DstSet = allocatedSets[i],
                        DstBinding = (uint)b,
                        DescriptorCount = 1,
                        DescriptorType = DescriptorType.StorageBuffer,
                        PBufferInfo = &bufferInfos[b]
                    };
                }
                _vk.UpdateDescriptorSets(dev, (uint)devBindings.Length, writes, 0, null);

                // 3. Записываем CommandBuffer
                var cmdAllocInfo = new CommandBufferAllocateInfo
                {
                    SType = StructureType.CommandBufferAllocateInfo,
                    Level = CommandBufferLevel.Primary,
                    CommandPool = _commandPools[i],
                    CommandBufferCount = 1
                };
                _vk.AllocateCommandBuffers(dev, &cmdAllocInfo, out cmdBuffers[i]);

                var beginInfo = new CommandBufferBeginInfo
                {
                    SType = StructureType.CommandBufferBeginInfo,
                    Flags = CommandBufferUsageFlags.OneTimeSubmitBit
                };
                _vk.BeginCommandBuffer(cmdBuffers[i], &beginInfo);

                _vk.CmdBindPipeline(cmdBuffers[i], PipelineBindPoint.Compute, kernel.Pipelines[i]);

                fixed (DescriptorSet* pSet = &allocatedSets[i])
                {
                    _vk.CmdBindDescriptorSets(cmdBuffers[i], PipelineBindPoint.Compute,
                        kernel.PipelineLayouts[i], 0, 1, pSet, 0, null);
                }

                if (getPushConstants != null && pushConstantSize > 0)
                {
                    getPushConstants(i, (IntPtr)pushDataPtr);
                    _vk.CmdPushConstants(cmdBuffers[i], kernel.PipelineLayouts[i],
                        ShaderStageFlags.ComputeBit, 0, pushConstantSize, pushDataPtr);
                }

                _vk.CmdDispatch(cmdBuffers[i], gx, gy, gz);
                _vk.EndCommandBuffer(cmdBuffers[i]);

                // 4. Отправляем в очередь
                _vk.ResetFences(dev, 1, ref _computeFences[i]);
                fixed (CommandBuffer* pCmd = &cmdBuffers[i])
                {
                    var submitInfo = new SubmitInfo
                    {
                        SType = StructureType.SubmitInfo,
                        CommandBufferCount = 1,
                        PCommandBuffers = pCmd
                    };
                    _vk.QueueSubmit(_computeQueues[i], 1, &submitInfo, _computeFences[i]);
                }
            }

            // 5. Синхронизация всех задействованных GPU
            for (int i = 0; i < n; i++)
            {
                if (cmdBuffers[i].Handle == 0) continue;

                Device dev = _logicalDevices[i];
                _vk.WaitForFences(dev, 1, ref _computeFences[i], true, ulong.MaxValue);

                _vk.FreeDescriptorSets(dev, _descriptorPools[i], 1, ref allocatedSets[i]);
                _vk.FreeCommandBuffers(dev, _commandPools[i], 1, ref cmdBuffers[i]);
            }
        }


        /// <summary>
        /// Аппаратно обнуляет все шарды VirtualBuffer на всех GPU (аналог OpenCLBufferFiller.FillZero).
        /// </summary>
        public unsafe void FillZero(VirtualBuffer vBuffer)
        {
            for (int i = 0; i < DeviceCount; i++)
            {
                long bytes = vBuffer.ShardSizesBytes[i];
                if (bytes <= 0) continue;

                // vkCmdFillBuffer требует кратность 4 байтам
                ulong alignedSize = (ulong)((bytes + 3) & ~3L);

                var allocInfo = new CommandBufferAllocateInfo
                {
                    SType = StructureType.CommandBufferAllocateInfo,
                    Level = CommandBufferLevel.Primary,
                    CommandPool = _commandPools[i],
                    CommandBufferCount = 1
                };
                _vk.AllocateCommandBuffers(_logicalDevices[i], &allocInfo, out var cmdBuf);

                var beginInfo = new CommandBufferBeginInfo
                {
                    SType = StructureType.CommandBufferBeginInfo,
                    Flags = CommandBufferUsageFlags.OneTimeSubmitBit
                };
                _vk.BeginCommandBuffer(cmdBuf, &beginInfo);
                _vk.CmdFillBuffer(cmdBuf, vBuffer.DeviceBuffers[i], 0, alignedSize, 0);
                _vk.EndCommandBuffer(cmdBuf);

                var submitInfo = new SubmitInfo
                {
                    SType = StructureType.SubmitInfo,
                    CommandBufferCount = 1,
                    PCommandBuffers = &cmdBuf
                };
                _vk.QueueSubmit(_computeQueues[i], 1, &submitInfo, default);
                _vk.QueueWaitIdle(_computeQueues[i]);
                _vk.FreeCommandBuffers(_logicalDevices[i], _commandPools[i], 1, &cmdBuf);
            }
        }
        // В классе VirtualDevice добавьте:
        private readonly Dictionary<string, SharedHostBuffer> _sharedBufferCache = new();

        public SharedHostBuffer GetOrCreateSharedBuffer(string bufferId, long requiredBytes)
        {
            if (_sharedBufferCache.TryGetValue(bufferId, out var existing))
            {
                if (existing.CapacityBytes >= requiredBytes)
                    return existing;

                existing.Dispose();
            }

            var shared = new SharedHostBuffer(_vk, _logicalDevices, _gpuInfos.ToArray(), bufferId, requiredBytes);
            _sharedBufferCache[bufferId] = shared;
            return shared;
        }
        public void CopyBuffer(VirtualBuffer src, VirtualBuffer dst)
        {
            for (int i = 0; i < DeviceCount; i++)
            {
                long bytes = src.ShardSizesBytes[i];
                if (bytes <= 0) continue;
                ExecuteSingleTimeCopy(i, src.DeviceBuffers[i], dst.DeviceBuffers[i], bytes);
            }
        }
        public unsafe void CopyBufferSlice(
            VirtualBuffer src, long srcOffsetBytes,
            VirtualBuffer dst, long dstOffsetBytes,
            long sizeBytes, int deviceIndex)
        {
            if (sizeBytes <= 0) return;

            var dev = _logicalDevices[deviceIndex];
            var cmdPool = _commandPools[deviceIndex];
            var queue = _computeQueues[deviceIndex];

            var allocInfo = new CommandBufferAllocateInfo
            {
                SType = StructureType.CommandBufferAllocateInfo,
                CommandPool = cmdPool,
                Level = CommandBufferLevel.Primary,
                CommandBufferCount = 1
            };

            _vk.AllocateCommandBuffers(dev, &allocInfo, out var cmd);
            var beginInfo = new CommandBufferBeginInfo
            {
                SType = StructureType.CommandBufferBeginInfo,
                Flags = CommandBufferUsageFlags.OneTimeSubmitBit
            };

            _vk.BeginCommandBuffer(cmd, &beginInfo);
            var region = new BufferCopy
            {
                SrcOffset = (ulong)srcOffsetBytes,
                DstOffset = (ulong)dstOffsetBytes,
                Size = (ulong)sizeBytes
            };
            _vk.CmdCopyBuffer(cmd, src.DeviceBuffers[deviceIndex], dst.DeviceBuffers[deviceIndex], 1, &region);
            _vk.EndCommandBuffer(cmd);

            var submitInfo = new SubmitInfo
            {
                SType = StructureType.SubmitInfo,
                CommandBufferCount = 1,
                PCommandBuffers = &cmd
            };

            _vk.QueueSubmit(queue, 1, &submitInfo, default);
            _vk.QueueWaitIdle(queue);
            _vk.FreeCommandBuffers(dev, cmdPool, 1, &cmd);
        }


        public Vk VkApi => _vk; 
        public Device[] LogicalDevices => _logicalDevices;
        // Добавьте эти поля в класс VirtualDevice:
        private readonly DescriptorPool[] _descriptorPools;
        private readonly Fence[] _computeFences;
    }
}