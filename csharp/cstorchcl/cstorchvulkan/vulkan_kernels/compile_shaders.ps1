# Находим все .slang файлы в текущей папке
# Если нужно искать и во вложенных папках, добавьте флаг -Recurse после Get-ChildItem
$slangFiles = Get-ChildItem -Filter "*.slang"

if ($slangFiles.Count -eq 0) {
    Write-Host "В текущей директории не найдено файлов .slang" -ForegroundColor Yellow
    exit
}

$totalErrors = 0

foreach ($file in $slangFiles) {
    $baseName = $file.BaseName
    $dir = $file.DirectoryName

    $outFp32 = Join-Path $dir "$($baseName)_f32.spv"
    $outFp16 = Join-Path $dir "$($baseName)_f16.spv"

    Write-Host "Компиляция: $($file.Name)..." -ForegroundColor Cyan

    # 1. Сборка FP32
    & slangc $file.FullName -target spirv -profile spirv_1_3 -entry main -stage compute -O3 -o $outFp32
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  [ОШИБКА] Не удалось собрать FP32 для $($file.Name)" -ForegroundColor Red
        $totalErrors++
    } else {
        Write-Host "  [OK] -> $($baseName)_fp32.spv" -ForegroundColor Green
    }

    # 2. Сборка FP16
    & slangc $file.FullName -target spirv -profile spirv_1_3 -entry main -stage compute -DUSE_FP16 -O3 -o $outFp16
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  [ОШИБКА] Не удалось собрать FP16 для $($file.Name)" -ForegroundColor Red
        $totalErrors++
    } else {
        Write-Host "  [OK] -> $($baseName)_fp16.spv" -ForegroundColor Green
    }
}

Write-Host "`nГотово! Обработано файлов: $($slangFiles.Count). Ошибок: $totalErrors." -ForegroundColor $(if ($totalErrors -eq 0) { "Green" } else { "Red" })
