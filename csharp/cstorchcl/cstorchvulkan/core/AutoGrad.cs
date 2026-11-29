using System;
using System.Collections.Generic;
using cstorchvk.compiler;

namespace cstorchvk.core
{
    public abstract class Op
    {
        public Tensor[] Inputs { get; protected set; } = Array.Empty<Tensor>();
        public Tensor Output { get; protected set; } = null!;

        // Каждый Op знает свой диспетчер операций NnVkGlob
        public NnVkGlob Engine { get; protected set; } = null!;

        // Больше не нужно передавать Context — вся работа идет через VirtualDevice внутри Engine
        public abstract Tensor[] Backward(Tensor gradOutput);
    }

    public static class AutoGrad
    {
        public static void Backward(Tensor target, NnVkGlob? engine = null)
        {
            if (target == null) throw new ArgumentNullException(nameof(target));

            var device = target.Device;

            // 1. Инициализируем градиент целевого скаляра Loss (dLoss/dLoss = 1.0f)
            target.RequiresGrad = true;
            target.InitGradient();
            HostSender.ToDevice(new float[] { 1.0f }, target.Grad!);

            // 2. Топологическая сортировка графа
            var topoOrder = new List<Tensor>();
            var visited = new HashSet<Tensor>();

            void BuildTopo(Tensor node)
            {
                if (!visited.Add(node)) return;

                if (node.Creator is Op op)
                {
                    engine ??= op.Engine; // Автоматически подхватываем NnVkGlob из графа
                    foreach (var input in op.Inputs)
                    {
                        BuildTopo(input);
                    }
                }
                topoOrder.Add(node);
            }

            BuildTopo(target);

            if (engine == null)
                throw new InvalidOperationException("В графе вычислений не найдено ни одной операции (Op).");

            // 3. Обнуляем старые буферы градиентов у промежуточных узлов (не трогая листовые веса модели!)
            foreach (var node in topoOrder)
            {
                if (node.Creator != null && node != target)
                {
                    if (node.Grad != null)
                        device.FillZero(node.Grad.DataBuffer);
                    else
                        node.InitGradient();
                }
            }

            // 4. Идем в обратном порядке и аккумулируем градиенты через NnVkGlob
            topoOrder.Reverse();

            foreach (var tensor in topoOrder)
            {
                if (tensor.Creator is Op op)
                {
                    Tensor[] inputGrads = op.Backward(tensor.Grad!);
                    if (inputGrads != null && inputGrads.Length > 0)
                    {
                        engine.AccumulateGradients(op.Inputs, inputGrads);
                    }
                }
            }
        }
    }
}
