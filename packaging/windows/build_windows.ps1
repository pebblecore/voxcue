# Gera dist\Voxcue\Voxcue.exe (PyInstaller --onedir) e, se disponivel, o instalador Inno Setup.
# Execute no Windows PowerShell na raiz do repositorio:
#   .\packaging\windows\build_windows.ps1

$ErrorActionPreference = "Stop"

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $RepoRoot

Write-Host "[1/4] Preparando ambiente virtual Windows (.venv)..." -ForegroundColor Cyan
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    python -m venv .venv
}
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"

Write-Host "[2/4] Instalando dependencias Windows (audio WASAPI, VAD, Whisper, Tray e PyInstaller)..." -ForegroundColor Cyan
& $Python -m pip install --upgrade pip
& $Python -m pip install -e ".[windows-stt,windows-app,build]"

Write-Host "[3/4] Gerando icone e executavel dist\Voxcue\Voxcue.exe..." -ForegroundColor Cyan
& $Python -c "from pathlib import Path; from src.desktop_tray import create_tray_icon_image; img = create_tray_icon_image(256); img.save(Path('packaging/windows/voxcue.ico'), sizes=[(16,16),(32,32),(48,48),(64,64),(128,128),(256,256)])"
& $Python -m PyInstaller --noconfirm --clean "packaging\windows\voxcue.spec"

$ExePath = Join-Path $RepoRoot "dist\Voxcue\Voxcue.exe"
if (-not (Test-Path $ExePath)) {
    throw "Falha: $ExePath nao foi gerado."
}
Write-Host "[OK] Executavel pronto em: $ExePath" -ForegroundColor Green

Write-Host "[4/4] Procurando Inno Setup (ISCC.exe) para gerar instalador .exe..." -ForegroundColor Cyan
$IsccCandidates = @(
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "${env:ProgramFiles}\Inno Setup 6\ISCC.exe",
    "${env:LOCALAPPDATA}\Programs\Inno Setup 6\ISCC.exe"
)
$Iscc = $IsccCandidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1

if ($Iscc) {
    & $Iscc "packaging\windows\installer.iss"
    Write-Host "[OK] Instalador gerado em: packaging\windows\Output\" -ForegroundColor Green
} else {
    Write-Host "[INFO] Inno Setup 6 nao encontrado. Voce ja pode rodar dist\Voxcue\Voxcue.exe diretamente!" -ForegroundColor Yellow
}
