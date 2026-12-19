using System;
using System.Collections.Generic;
using System.Text;

namespace cstorchvk.core
{
    public unsafe class Tensor : IDisposable
    {
        public int[] Shape { get; private set; }
        public int[] Strides { get; private set; }
        public long Size { get; }
        public bool RequiresGrad { get; set; }
        public string TensorID { get; }

        // Привязка к виртуальному устройству вместо статического реестра очередей
        public VirtualDevice Device { get; }

        // Ленивое получение/создание шардированного буфера из кэша VirtualDevice
       // public VirtualBuffer DataBuffer => Device.CreateFloatBuffer(TensorID, Size, MemoryAccess.DeviceOnly);

        public Tensor? Grad { get; set; }
        public object? Creator { get; set; }

        public Tensor(int[] shape, VirtualDevice device, string tensorId, bool requiresGrad = false)
        {
            if (shape == null || shape.Length == 0)
                throw new ArgumentException("Форма тензора должна содержать хотя бы одно измерение.", nameof(shape));

            Device = device ?? throw new ArgumentNullException(nameof(device));
            Shape = (int[])shape.Clone();
            Size = CalculateSize(shape);
            Strides = CalculateStrides(shape);
            TensorID = tensorId;
            RequiresGrad = requiresGrad;
        }

        // Конструктор для Float32 массива (автоматически конвертирует в Half, если Device в FP16)
        public Tensor(float[] data, int[] shape, VirtualDevice device, string tensorId, bool requiresGrad = false)
            : this(shape, device, tensorId, requiresGrad)
        {
            if (data.Length != Size)
                throw new ArgumentException($"Ожидалось элементов: {Size}, получено: {data.Length}.");

            if (device.DefaultDataType == DataType.Float32)
            {
                fixed (float* pData = data)
                    Device.CreateFloatBuffer(TensorID, Size, MemoryAccess.HostVisible, (IntPtr)pData);
            }
            else
            {
                Half[] halfData = new Half[data.Length];
                for (int i = 0; i < data.Length; i++) halfData[i] = (Half)data[i];
                fixed (Half* pData = halfData)
                    Device.CreateFloatBuffer(TensorID, Size, MemoryAccess.HostVisible, (IntPtr)pData);
            }
        }

        // Конструктор для Float16 (C# Half) массива (автоматически конвертирует в float, если Device в FP32)
        public Tensor(Half[] data, int[] shape, VirtualDevice device, string tensorId, bool requiresGrad = false)
            : this(shape, device, tensorId, requiresGrad)
        {
            if (data.Length != Size)
                throw new ArgumentException($"Ожидалось элементов: {Size}, получено: {data.Length}.");

            if (device.DefaultDataType == DataType.Float16)
            {
                fixed (Half* pData = data)
                    Device.CreateFloatBuffer(TensorID, Size, MemoryAccess.HostVisible, (IntPtr)pData);
            }
            else
            {
                float[] floatData = new float[data.Length];
                for (int i = 0; i < data.Length; i++) floatData[i] = (float)data[i];
                fixed (float* pData = floatData)
                    Device.CreateFloatBuffer(TensorID, Size, MemoryAccess.HostVisible, (IntPtr)pData);
            }
        }

        private readonly VirtualBuffer? _customBuffer;

        // Если передан внешний буфер — отдаём его, иначе берём из кэша VirtualDevice по TensorID
        public VirtualBuffer DataBuffer => _customBuffer ?? Device.CreateFloatBuffer(TensorID, Size, MemoryAccess.DeviceOnly);

        public Tensor(int[] shape, VirtualDevice device, string tensorId, bool requiresGrad = false, VirtualBuffer? existingBuffer = null)
        {
            if (shape == null || shape.Length == 0)
                throw new ArgumentException("Форма тензора должна содержать хотя бы одно измерение.", nameof(shape));

            Device = device ?? throw new ArgumentNullException(nameof(device));
            Shape = (int[])shape.Clone();
            Size = CalculateSize(shape);
            Strides = CalculateStrides(shape);
            TensorID = tensorId;
            RequiresGrad = requiresGrad;
            _customBuffer = existingBuffer;
        }

        public void InitGradient()
        {
            if (!RequiresGrad || Grad != null) return;
            Grad = new Tensor(Shape, Device, TensorID + "_grad", requiresGrad: false);
            Device.FillZero(Grad.DataBuffer);
        }


        public void ReShape(int[] newShape)
        {
            if (CalculateSize(newShape) != Size)
                throw new InvalidOperationException("Несовпадение общего числа элементов при ReShape.");

            Shape = (int[])newShape.Clone();
            Strides = CalculateStrides(Shape);
        }

        private static long CalculateSize(int[] shape)
        {
            long total = 1;
            foreach (int dim in shape)
            {
                if (dim <= 0) throw new ArgumentException($"Некорректная размерность: {dim}");
                total *= dim;
            }
            return total;
        }

        private static int[] CalculateStrides(int[] shape)
        {
            int[] strides = new int[shape.Length];
            int currentStride = 1;
            for (int i = shape.Length - 1; i >= 0; i--)
            {
                strides[i] = currentStride;
                currentStride *= shape[i];
            }
            return strides;
        }

        public void Dispose()
        {
            Grad?.Dispose();
            Grad = null;
            // Сами VkBuffer живут в кэше VirtualDevice и переиспользуются по TensorID
        }
        // Добавьте в класс Tensor:
        /// <summary>
        /// Возвращает новое представление тензора с другой формой, разделяющее тот же буфер памяти GPU (zero-copy).
        /// </summary>
        public Tensor View(int[] newShape, string? viewId = null)
        {
            if (CalculateSize(newShape) != Size)
                throw new InvalidOperationException("Несовпадение общего числа элементов при View.");

            // Создаём новый объект Tensor с тем же TensorID (значит, он возьмёт тот же VirtualBuffer из кэша!)
            var viewTensor = new Tensor(newShape, Device, viewId ?? TensorID, RequiresGrad);

            // Если View с новым ID, привязываем тот же DataBuffer напрямую (или просто используем тот же TensorID)
            if (RequiresGrad)
            {
                viewTensor.Creator = new ReshapeOp(this, viewTensor);
            }

            return viewTensor;
        }

    }
}
