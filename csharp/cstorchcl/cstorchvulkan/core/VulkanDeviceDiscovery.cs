using Silk.NET.Vulkan;
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;

namespace cstorchvk.core
{
    public static unsafe class VulkanDeviceDiscovery
    {
        public static List<GpuDeviceInfo> GetSupportedDevices(Vk vk, Instance instance)
        {
            var result = new List<GpuDeviceInfo>();

            uint deviceCount = 0;
            vk.EnumeratePhysicalDevices(instance, &deviceCount, null);
            if (deviceCount == 0) return result;

            var physicalDevices = new PhysicalDevice[deviceCount];
            fixed (PhysicalDevice* pDevices = physicalDevices)
            {
                vk.EnumeratePhysicalDevices(instance, &deviceCount, pDevices);
            }

            foreach (var physDev in physicalDevices)
            {
                vk.GetPhysicalDeviceProperties(physDev, out var props);

                // Ищем семейство очередей с поддержкой Compute (вычислений)
                uint queueFamilyCount = 0;
                vk.GetPhysicalDeviceQueueFamilyProperties(physDev, &queueFamilyCount, null);
                var queueFamilies = new QueueFamilyProperties[queueFamilyCount];
                fixed (QueueFamilyProperties* pFamilies = queueFamilies)
                {
                    vk.GetPhysicalDeviceQueueFamilyProperties(physDev, &queueFamilyCount, pFamilies);
                }

                int computeQueueIndex = -1;
                for (uint i = 0; i < queueFamilyCount; i++)
                {
                    if ((queueFamilies[i].QueueFlags & QueueFlags.ComputeBit) != 0)
                    {
                        computeQueueIndex = (int)i;
                        break;
                    }
                }

                // Если устройство не поддерживает Compute-шейдеры, пропускаем
                if (computeQueueIndex == -1) continue;

                // Проверяем поддержку Float16 (VK_KHR_shader_float16_int8)
                var float16Features = new PhysicalDeviceShaderFloat16Int8Features
                {
                    SType = StructureType.PhysicalDeviceShaderFloat16Int8Features
                };
                var features2 = new PhysicalDeviceFeatures2
                {
                    SType = StructureType.PhysicalDeviceFeatures2,
                    PNext = &float16Features
                };
                vk.GetPhysicalDeviceFeatures2(physDev, &features2);

                string deviceName = Marshal.PtrToStringAnsi((IntPtr)props.DeviceName) ?? "Unknown GPU";

                result.Add(new GpuDeviceInfo
                {
                    PhysicalDevice = physDev,
                    Name = deviceName,
                    VendorId = props.VendorID,
                    DeviceType = props.DeviceType,
                    ComputeQueueFamilyIndex = (uint)computeQueueIndex,
                    SupportsFloat16 = float16Features.ShaderFloat16
                });
            }

            return result;
        }
    }
}
