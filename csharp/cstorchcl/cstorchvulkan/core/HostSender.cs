using System;
using System.Linq;
using System.Text;

namespace cstorchvk.core
{
    /// <summary>
    /// Безопасный фасад для отправки данных из RAM (CPU) в VRAM виртуального устройства.
    /// </summary>
    public static class HostSender
    {
        public static unsafe void ToDevice(float[] data, Tensor tensor)
        {
            if (data == null) throw new ArgumentNullException(nameof(data));
            if (tensor == null) throw new ArgumentNullException(nameof(tensor));
            if (data.Length != tensor.Size)
                throw new ArgumentException($"Несовпадение размера: массив {data.Length}, тензор {tensor.Size}");

            if (tensor.Device.DefaultDataType == DataType.Float32)
            {
                fixed (float* pData = data)
                {
                    tensor.Device.UploadBuffer(tensor.DataBuffer, (IntPtr)pData, (long)data.Length * sizeof(float));
                }
            }
            else // Float16: конвертируем float[] -> Half[] перед отправкой
            {
                Half[] halfData = new Half[data.Length];
                for (int i = 0; i < data.Length; i++) halfData[i] = (Half)data[i];

                fixed (Half* pHalf = halfData)
                {
                    tensor.Device.UploadBuffer(tensor.DataBuffer, (IntPtr)pHalf, (long)halfData.Length * sizeof(ushort));
                }
            }
        }

        public static unsafe void ToDevice(Half[] data, Tensor tensor)
        {
            if (data == null) throw new ArgumentNullException(nameof(data));
            if (tensor == null) throw new ArgumentNullException(nameof(tensor));
            if (data.Length != tensor.Size)
                throw new ArgumentException($"Несовпадение размера: массив {data.Length}, тензор {tensor.Size}");

            if (tensor.Device.DefaultDataType == DataType.Float16)
            {
                fixed (Half* pData = data)
                {
                    tensor.Device.UploadBuffer(tensor.DataBuffer, (IntPtr)pData, (long)data.Length * sizeof(ushort));
                }
            }
            else // Float32: конвертируем Half[] -> float[]
            {
                float[] floatData = new float[data.Length];
                for (int i = 0; i < data.Length; i++) floatData[i] = (float)data[i];

                fixed (float* pFloat = floatData)
                {
                    tensor.Device.UploadBuffer(tensor.DataBuffer, (IntPtr)pFloat, (long)floatData.Length * sizeof(float));
                }
            }
        }
    }

    /// <summary>
    /// Безопасный фасад для скачивания данных и градиентов из VirtualDevice в RAM и их отладочного вывода.
    /// </summary>
    public static class HostReturner
    {
        public static float[] ToCpu(Tensor tensor)
        {
            if (tensor == null) throw new ArgumentNullException(nameof(tensor));
            return DownloadAsFloatArray(tensor.DataBuffer, tensor.Size, tensor.Device);
        }

        public static Half[] ToCpuHalf(Tensor tensor)
        {
            if (tensor == null) throw new ArgumentNullException(nameof(tensor));
            return DownloadAsHalfArray(tensor.DataBuffer, tensor.Size, tensor.Device);
        }

        public static float[] ToCpuGrad(Tensor tensor)
        {
            if (tensor == null) throw new ArgumentNullException(nameof(tensor));
            if (tensor.Grad == null)
                throw new InvalidOperationException("У тензора отсутствует буфер градиентов (RequiresGrad = false или Backward не вызывался).");

            return DownloadAsFloatArray(tensor.Grad.DataBuffer, tensor.Grad.Size, tensor.Device);
        }

        private static unsafe float[] DownloadAsFloatArray(VirtualBuffer buffer, long size, VirtualDevice device)
        {
            float[] result = new float[size];

            if (device.DefaultDataType == DataType.Float32)
            {
                fixed (float* pRes = result)
                {
                    device.DownloadBuffer(buffer, (IntPtr)pRes, size * sizeof(float));
                }
            }
            else
            {
                Half[] tempHalf = new Half[size];
                fixed (Half* pHalf = tempHalf)
                {
                    device.DownloadBuffer(buffer, (IntPtr)pHalf, size * sizeof(ushort));
                }
                for (int i = 0; i < size; i++) result[i] = (float)tempHalf[i];
            }

            return result;
        }

        private static unsafe Half[] DownloadAsHalfArray(VirtualBuffer buffer, long size, VirtualDevice device)
        {
            Half[] result = new Half[size];

            if (device.DefaultDataType == DataType.Float16)
            {
                fixed (Half* pRes = result)
                {
                    device.DownloadBuffer(buffer, (IntPtr)pRes, size * sizeof(ushort));
                }
            }
            else
            {
                float[] tempFloat = new float[size];
                fixed (float* pFloat = tempFloat)
                {
                    device.DownloadBuffer(buffer, (IntPtr)pFloat, size * sizeof(float));
                }
                for (int i = 0; i < size; i++) result[i] = (Half)tempFloat[i];
            }

            return result;
        }

        public static void PrintTensor(Tensor tensor, string name = "Tensor", bool printGrad = false)
        {
            if (tensor == null) return;

            string separator = new string('=', 60);
            string typeName = tensor.Device.DefaultDataType == DataType.Float16 ? "System.Half (float16)" : "System.Single (float32)";

            Console.WriteLine(separator);
            Console.WriteLine($"ОТЛАДКА ТЕНЗОРА: {name}");
            Console.WriteLine($"• Форма (Shape): [{string.Join(", ", tensor.Shape)}]");
            Console.WriteLine($"• Всего элементов: {tensor.Size} (Шардов GPU: {tensor.Device.DeviceCount})");
            Console.WriteLine($"• Тип данных: {typeName}");
            Console.WriteLine(separator);

            float[] data = ToCpu(tensor);
            Console.WriteLine("Данные (Forward):");
            PrintFormattedArray(data);

            double sum = 0;
            for (int i = 0; i < data.Length; i++) sum += data[i];
            Console.WriteLine($"Среднее значение: {(sum / data.Length):F6}");

            if (printGrad)
            {
                Console.WriteLine("\nГрадиенты (Backward):");
                if (tensor.Grad != null)
                {
                    float[] gradData = ToCpuGrad(tensor);
                    PrintFormattedArray(gradData);
                }
                else
                {
                    Console.WriteLine("[Градиенты отсутствуют / RequiresGrad = false]");
                }
            }
            Console.WriteLine(separator + "\n");
        }

        private static void PrintFormattedArray(float[] array)
        {
            const int maxElementsToShow = 12;
            if (array.Length <= maxElementsToShow)
            {
                Console.WriteLine($" [{string.Join(", ", array.Select(x => x.ToString("F4").Replace(",", ".")))}]");
            }
            else
            {
                var sb = new StringBuilder(" [");
                for (int i = 0; i < 3; i++)
                    sb.Append(array[i].ToString("F4").Replace(",", ".") + ", ");
                sb.Append("..., ");
                for (int i = array.Length - 3; i < array.Length; i++)
                {
                    sb.Append(array[i].ToString("F4").Replace(",", "."));
                    if (i < array.Length - 1) sb.Append(", ");
                }
                sb.Append("]");
                Console.WriteLine(sb.ToString());
            }
        }
    }
}
