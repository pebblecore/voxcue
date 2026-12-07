# Gera dist\Voxcue\Voxcue.exe (PyInstaller --onedir), valida com --smoke-test e compila
# o instalador Inno Setup + pacote portatil ZIP.
# Execute no Windows PowerShell na raiz do repositorio:
#   powershell -ExecutionPolicy Bypass -File .\packaging\windows\build_windows.ps1

param(
    [switch]$RequireInstaller
)

$ErrorActionPreference = "Stop"

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $RepoRoot

Write-Host "[1/6] Preparando ambiente virtual Windows (.venv)..." -ForegroundColor Cyan
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    python -m venv .venv
}
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"

Write-Host "[2/6] Instalando PyTorch CPU enxuto, ONNXRuntime e dependencias Windows..." -ForegroundColor Cyan
& $Python -m pip install --upgrade pip
& $Python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $Python -m pip install onnxruntime
& $Python -m pip install -e ".[windows-stt,windows-app,build]"

Write-Host "[3/6] Gerando icone e executavel dist\Voxcue\Voxcue.exe..." -ForegroundColor Cyan
& $Python -c "from pathlib import Path; from src.desktop_tray import create_tray_icon_image; img = create_tray_icon_image(256); img.save(Path('packaging/windows/voxcue.ico'), sizes=[(16,16),(32,32),(48,48),(64,64),(128,128),(256,256)])"
& $Python -m PyInstaller --noconfirm --clean "packaging\windows\voxcue.spec"

$ExePath = Join-Path $RepoRoot "dist\Voxcue\Voxcue.exe"
if (-not (Test-Path $ExePath)) {
    throw "Falha: $ExePath nao foi gerado."
}
Write-Host "[OK] Executavel gerado em: $ExePath" -ForegroundColor Green

Write-Host "[4/6] Executando smoke-test real do Voxcue.exe empacotado..." -ForegroundColor Cyan
$SmokeOut = Join-Path $RepoRoot "dist\smoke_result.txt"
if (Test-Path $SmokeOut) { Remove-Item $SmokeOut -Force }
$Proc = Start-Process -FilePath $ExePath -ArgumentList @("--smoke-test", "--smoke-test-out", $SmokeOut) -Wait -PassThru
$SmokeContent = if (Test-Path $SmokeOut) { Get-Content $SmokeOut -Raw } else { "<sem arquivo de saida>" }
if ($Proc.ExitCode -ne 0 -or ($SmokeContent -notmatch "SMOKE_TEST_OK")) {
    Write-Host "Saida do smoke-test:" -ForegroundColor Red
    Write-Host $SmokeContent
    throw "Smoke-test do Voxcue.exe falhou (exit=$($Proc.ExitCode))."
}
Write-Host "[OK] Smoke-test do Voxcue.exe passou: SMOKE_TEST_OK" -ForegroundColor Green

Write-Host "[5/6] Empacotando versao portatil ZIP..." -ForegroundColor Cyan
$OutputDir = Join-Path $RepoRoot "packaging\windows\Output"
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$ZipPath = Join-Path $OutputDir "Voxcue-win64-portable.zip"
if (Test-Path $ZipPath) { Remove-Item $ZipPath -Force }
Compress-Archive -Path (Join-Path $RepoRoot "dist\Voxcue\*") -DestinationPath $ZipPath -CompressionLevel Optimal
Write-Host "[OK] ZIP portatil gerado em: $ZipPath" -ForegroundColor Green

Write-Host "[6/6] Compilando instalador Windows (Inno Setup)..." -ForegroundColor Cyan
$IsccCandidates = @(
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "${env:ProgramFiles}\Inno Setup 6\ISCC.exe",
    "${env:LOCALAPPDATA}\Programs\Inno Setup 6\ISCC.exe"
)
$Iscc = $IsccCandidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1

if ($Iscc) {
    & $Iscc "packaging\windows\installer.iss"
    Write-Host "[OK] Instalador gerado em: $OutputDir" -ForegroundColor Green
} elseif ($RequireInstaller) {
    throw "Inno Setup 6 (ISCC.exe) nao encontrado, mas -RequireInstaller foi solicitado."
} else {
    Write-Host "[INFO] Inno Setup 6 nao encontrado. Use $ExePath ou $ZipPath diretamente." -ForegroundColor Yellow
}
