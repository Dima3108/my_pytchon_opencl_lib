using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using Silk.NET.Shaderc;
using Silk.NET.Vulkan;
using cstorchvk.core;

namespace cstorchvk.compiler
{
    public static unsafe class JITProgramCache
    {
        // Кэш скомпилированных байткодов SPIR-V (ключ: путь к файлу или SHA256 от исходного кода + язык)
        private static readonly Dictionary<string, byte[]> _spirvCache = new();
        // Кэш готовых объектов VulkanKernel
        private static readonly Dictionary<string, VulkanKernel> _kernelCache = new();
        private static readonly object _lock = new();

        /// <summary>
        /// 1. Загружает скомпилированный .spv файл и создает словарь ядер по их именам (точкам входа).
        /// </summary>
        public static Dictionary<string, VulkanKernel> LoadFromCompiledFile(
            VirtualDevice device,
            string spvFilePath,
            string[] kernelNames,
            uint bindingCount = 8,
            uint pushConstantSize = 64)
        {
            if (device == null) throw new ArgumentNullException(nameof(device));
            if (string.IsNullOrWhiteSpace(spvFilePath)) throw new ArgumentNullException(nameof(spvFilePath));
            if (!File.Exists(spvFilePath))
                throw new FileNotFoundException($"Скомпилированный SPIR-V файл не найден: {spvFilePath}");

            string fullPath = Path.GetFullPath(spvFilePath);
            var result = new Dictionary<string, VulkanKernel>(kernelNames.Length);

            lock (_lock)
            {
                if (!_spirvCache.TryGetValue(fullPath, out byte[]? spirvBytes))
                {
                    spirvBytes = File.ReadAllBytes(fullPath);
                    _spirvCache[fullPath] = spirvBytes;
                }

                foreach (string kernelName in kernelNames)
                {
                    string cacheKey = $"{fullPath}::{kernelName}";
                    if (!_kernelCache.TryGetValue(cacheKey, out var kernel))
                    {
                        kernel = new VulkanKernel(
                            device.VkApi,
                            device.LogicalDevices,
                            kernelName,
                            spirvBytes,
                            bindingCount,
                            pushConstantSize);

                        _kernelCache[cacheKey] = kernel;
                    }
                    result[kernelName] = kernel;
                }
            }

            return result;
        }

        /// <summary>
        /// 2. Компилирует исходный код (GLSL, HLSL, SLANG) в SPIR-V и возвращает словарь готовых ядер.
        /// </summary>
        public static Dictionary<string, VulkanKernel> CompileFromSource(
            VirtualDevice device,
            string source,
            ShaderLanguage language,
            string[] kernelNames,
            uint bindingCount = 8,
            uint pushConstantSize = 64)
        {
            if (device == null) throw new ArgumentNullException(nameof(device));
            if (string.IsNullOrWhiteSpace(source)) throw new ArgumentNullException(nameof(source));

            string sourceHash = ComputeSha256($"{language}::{source}");
            var result = new Dictionary<string, VulkanKernel>(kernelNames.Length);

            lock (_lock)
            {
                // Для Slang, если в одном файле несколько точек входа, компилируем или модуль целиком,
                // или каждую точку входа отдельно (для GLSL/HLSL один SPIR-V обычно на 1 entry point,
                // но SPIR-V поддерживает и несколько).
                if (language == ShaderLanguage.GLSL || language == ShaderLanguage.HLSL)
                {
                    foreach (string kernelName in kernelNames)
                    {
                        string cacheKey = $"{sourceHash}::{kernelName}";
                        if (!_kernelCache.TryGetValue(cacheKey, out var kernel))
                        {
                            byte[] spirvBytes = CompileWithShaderc(source, language, kernelName);
                            kernel = new VulkanKernel(
                                device.VkApi,
                                device.LogicalDevices,
                                kernelName,
                                spirvBytes,
                                bindingCount,
                                pushConstantSize);

                            _kernelCache[cacheKey] = kernel;
                        }
                        result[kernelName] = kernel;
                    }
                }
                else if (language == ShaderLanguage.SLANG)
                {
                    if (!_spirvCache.TryGetValue(sourceHash, out byte[]? spirvBytes))
                    {
                        spirvBytes = CompileSlangToSpirv(source, kernelNames);
                        _spirvCache[sourceHash] = spirvBytes;
                    }

                    foreach (string kernelName in kernelNames)
                    {
                        string cacheKey = $"{sourceHash}::{kernelName}";
                        if (!_kernelCache.TryGetValue(cacheKey, out var kernel))
                        {
                            kernel = new VulkanKernel(
                                device.VkApi,
                                device.LogicalDevices,
                                kernelName,
                                spirvBytes,
                                bindingCount,
                                pushConstantSize);

                            _kernelCache[cacheKey] = kernel;
                        }
                        result[kernelName] = kernel;
                    }
                }
            }

            return result;
        }

        // --- Внутренний компилятор GLSL / HLSL через Silk.NET.Shaderc ---
        private static byte[] CompileWithShaderc(string source, ShaderLanguage lang, string entryPoint)
        {
            using var shaderc = Shaderc.GetApi();
           

            Compiler* compiler = shaderc.CompilerInitialize();
            CompileOptions* options = shaderc.CompileOptionsInitialize();
 // В Silk.NET.Shaderc версия окружения передается через EnvVersion.Vulkan12:
            shaderc.CompileOptionsSetTargetEnv(options, TargetEnv.Vulkan, (uint)EnvVersion.Vulkan12);

            try
            {
                shaderc.CompileOptionsSetSourceLanguage(options,
                    lang == ShaderLanguage.HLSL ? SourceLanguage.Hlsl : SourceLanguage.Glsl);
                shaderc.CompileOptionsSetOptimizationLevel(options, OptimizationLevel.Performance);

                // Целевой профиль Vulkan 1.2 (включает поддержку Float16/Int8 из коробки)
                shaderc.CompileOptionsSetTargetEnv(options, TargetEnv.Vulkan, (uint)EnvVersion.Vulkan12);

                CompilationResult* res = shaderc.CompileIntoSpv(
                    compiler,
                    source,
                    (nuint)Encoding.UTF8.GetByteCount(source),
                    ShaderKind.ComputeShader,
                    "jit_kernel",
                    entryPoint,
                    options);

                try
                {
                    if (shaderc.ResultGetCompilationStatus(res) != CompilationStatus.Success)
                    {
                        string err = shaderc.ResultGetErrorMessageS(res);
                        throw new InvalidOperationException($"Ошибка JIT-компиляции ({lang}, entry: {entryPoint}):\n{err}");
                    }

                    nuint length = shaderc.ResultGetLength(res);
                    byte* bytesPtr = shaderc.ResultGetBytes(res);

                    byte[] spirv = new byte[length];
                    fixed (byte* pDst = spirv)
                    {
                        System.Buffer.MemoryCopy(bytesPtr, pDst, (long)length, (long)length);
                    }
                    return spirv;
                }
                finally
                {
                    shaderc.ResultRelease(res);
                }
            }
            finally
            {
                shaderc.CompileOptionsRelease(options);
                shaderc.CompilerRelease(compiler);
            }
        }

        // --- Внутренний компилятор SLANG ---
        private static byte[] CompileSlangToSpirv(string source, string[] entryPoints)
        {
            // Для динамического Slang используем временный файл + вызов slangc (или Slang C-API)
            string tempDir = Path.GetTempPath();
            string id = Guid.NewGuid().ToString("N");
            string srcPath = Path.Combine(tempDir, $"jit_{id}.slang");
            string spvPath = Path.Combine(tempDir, $"jit_{id}.spv");

            try
            {
                File.WriteAllText(srcPath, source);

                string entriesArg = string.Join(" ", entryPoints.Select(e => $"-entry {e}"));
                var psi = new ProcessStartInfo
                {
                    FileName = "slangc", // Убедитесь, что slangc.exe в PATH или рядом с бинарником
                    Arguments = $"\"{srcPath}\" -target spirv -profile spirv_1_5 {entriesArg} -o \"{spvPath}\"",
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true
                };

                using var proc = Process.Start(psi)
                    ?? throw new InvalidOperationException("Не удалось запустить компилятор slangc.");
                string stderr = proc.StandardError.ReadToEnd();
                proc.WaitForExit();

                if (proc.ExitCode != 0 || !File.Exists(spvPath))
                    throw new InvalidOperationException($"Ошибка компиляции Slang:\n{stderr}");

                return File.ReadAllBytes(spvPath);
            }
            finally
            {
                if (File.Exists(srcPath)) File.Delete(srcPath);
                if (File.Exists(spvPath)) File.Delete(spvPath);
            }
        }

        private static string ComputeSha256(string input)

{
byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(input));
return Convert.ToHexString(hash);
}
public static void ClearCache()
        {
            lock (_lock)
            {
                foreach (var kernel in _kernelCache.Values)
                    kernel.Dispose();
                _kernelCache.Clear();
                _spirvCache.Clear();
            }
        }
    }
}