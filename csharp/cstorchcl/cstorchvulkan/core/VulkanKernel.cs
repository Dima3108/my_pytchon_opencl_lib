using System;
using System.Runtime.InteropServices;
using Silk.NET.Vulkan;

namespace cstorchvk.compiler
{
    public enum ShaderLanguage
    {
        GLSL,
        HLSL,
        SLANG
    }

    /// <summary>
    /// Инкапсулирует скомпилированный Compute Pipeline и его Layout для всех GPU в VirtualDevice.
    /// </summary>
    public unsafe class VulkanKernel : IDisposable
    {
        private readonly Vk _vk;
        private readonly Device[] _devices;

        public string Name { get; }
        public Pipeline[] Pipelines { get; }
        public PipelineLayout[] PipelineLayouts { get; }
        public DescriptorSetLayout[] DescriptorSetLayouts { get; }
        public uint BindingCount { get; }
        public uint PushConstantSize { get; }

        public VulkanKernel(
            Vk vk,
            Device[] devices,
            string entryPointName,
            byte[] spirvBytes,
            uint bindingCount = 8,
            uint pushConstantSize = 64)
        {
            _vk = vk;
            _devices = devices;
            Name = entryPointName;
            BindingCount = bindingCount;
            PushConstantSize = pushConstantSize;

            int devCount = devices.Length;
            Pipelines = new Pipeline[devCount];
            PipelineLayouts = new PipelineLayout[devCount];
            DescriptorSetLayouts = new DescriptorSetLayout[devCount];

            byte* pEntryName = (byte*)Marshal.StringToHGlobalAnsi(entryPointName);

            try
            {
                for (int i = 0; i < devCount; i++)
                {
                    CreatePipelineForDevice(i, spirvBytes, pEntryName);
                }
            }
            finally
            {
                Marshal.FreeHGlobal((IntPtr)pEntryName);
            }
        }

        private void CreatePipelineForDevice(int devIdx, byte[] spirvBytes, byte* pEntryName)
        {
            Device dev = _devices[devIdx];

            // 1. Создаем ShaderModule из байткода SPIR-V
            ShaderModule shaderModule;
            fixed (byte* pCode = spirvBytes)
            {
                var moduleInfo = new ShaderModuleCreateInfo
                {
                    SType = StructureType.ShaderModuleCreateInfo,
                    CodeSize = (nuint)spirvBytes.Length,
                    PCode = (uint*)pCode
                };

                if (_vk.CreateShaderModule(dev, &moduleInfo, null, out shaderModule) != Result.Success)
                    throw new InvalidOperationException($"Не удалось создать ShaderModule для ядра '{Name}' на GPU #{devIdx}");
            }

            try
            {
                // 2. Создаем универсальный DescriptorSetLayout (слоты 0..BindingCount-1 под StorageBuffer)
                var bindings = stackalloc DescriptorSetLayoutBinding[(int)BindingCount];
                for (uint b = 0; b < BindingCount; b++)
                {
                    bindings[b] = new DescriptorSetLayoutBinding
                    {
                        Binding = b,
                        DescriptorType = DescriptorType.StorageBuffer,
                        DescriptorCount = 1,
                        StageFlags = ShaderStageFlags.ComputeBit
                    };
                }

                var setLayoutInfo = new DescriptorSetLayoutCreateInfo
                {
                    SType = StructureType.DescriptorSetLayoutCreateInfo,
                    BindingCount = BindingCount,
                    PBindings = bindings
                };
                _vk.CreateDescriptorSetLayout(dev, &setLayoutInfo, null, out DescriptorSetLayouts[devIdx]);

                // 3. Создаем PipelineLayout с поддержкой Push Constants (быстрая передача скаляров)
                var pushRange = new PushConstantRange
                {
                    StageFlags = ShaderStageFlags.ComputeBit,
                    Offset = 0,
                    Size = PushConstantSize
                };

                fixed (DescriptorSetLayout* pSetLayout = &DescriptorSetLayouts[devIdx])
                {
                    var pipelineLayoutInfo = new PipelineLayoutCreateInfo
                    {
                        SType = StructureType.PipelineLayoutCreateInfo,
                        SetLayoutCount = 1,
                        PSetLayouts = pSetLayout,
                        PushConstantRangeCount = PushConstantSize > 0 ? 1u : 0u,
                        PPushConstantRanges = PushConstantSize > 0 ? &pushRange : null
                    };
                    _vk.CreatePipelineLayout(dev, &pipelineLayoutInfo, null, out PipelineLayouts[devIdx]);
                }

                // 4. Компилируем Compute Pipeline для конкретной точки входа (entryPointName)
                var stageInfo = new PipelineShaderStageCreateInfo
                {
                    SType = StructureType.PipelineShaderStageCreateInfo,
                    Stage = ShaderStageFlags.ComputeBit,
                    Module = shaderModule,
                    PName = pEntryName
                };

                var pipelineInfo = new ComputePipelineCreateInfo
                {
                    SType = StructureType.ComputePipelineCreateInfo,
                    Stage = stageInfo,
                    Layout = PipelineLayouts[devIdx]
                };

                if (_vk.CreateComputePipelines(dev, default, 1, &pipelineInfo, null, out Pipelines[devIdx]) != Result.Success)
                    throw new InvalidOperationException($"Ошибка создания ComputePipeline для ядра '{Name}' на GPU #{devIdx}");
            }
            finally
            {
                // ShaderModule больше не нужен после создания Pipeline
                _vk.DestroyShaderModule(dev, shaderModule, null);
            }
        }

        public void Dispose()
        {
            for (int i = 0; i < _devices.Length; i++)
            {
                _vk.DestroyPipeline(_devices[i], Pipelines[i], null);
                _vk.DestroyPipelineLayout(_devices[i], PipelineLayouts[i], null);
                _vk.DestroyDescriptorSetLayout(_devices[i], DescriptorSetLayouts[i], null);
            }
        }
    }
}
