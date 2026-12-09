$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Tools = Join-Path $Root 'tools'
$TessDir = Join-Path $Tools 'tesseract'
$Venv = Join-Path $Root '.venv'
$TessExe = Join-Path $TessDir 'tesseract.exe'

Write-Host '== AI docs Classifier - Windows installer ==' -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $Tools | Out-Null

$python = Get-Command py -ErrorAction SilentlyContinue
if (-not $python) { $python = Get-Command python -ErrorAction SilentlyContinue }
if (-not $python) {
  Write-Host 'Python 3 is required. Install it from https://www.python.org/downloads/windows/ and rerun this file.' -ForegroundColor Red
  exit 1
}

if (-not (Test-Path (Join-Path $Venv 'Scripts\python.exe'))) {
  & $python.Source -3 -m venv $Venv
  if ($LASTEXITCODE -ne 0) { & $python.Source -m venv $Venv }
}
$venvPython = Join-Path $Venv 'Scripts\python.exe'
& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install -r (Join-Path $Root 'requirements.txt')

if (-not (Test-Path $TessExe)) {
  $winget = Get-Command winget -ErrorAction SilentlyContinue
  if ($winget) {
    Write-Host 'Installing Tesseract with winget...' -ForegroundColor Yellow
    & winget install -e --id UB-Mannheim.TesseractOCR --accept-source-agreements --accept-package-agreements
  }

  $system = @(
    (Join-Path ${env:ProgramFiles} 'Tesseract-OCR\tesseract.exe'),
    (Join-Path ${env:ProgramFiles(x86)} 'Tesseract-OCR\tesseract.exe')
  ) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1

  if ($system) {
    Write-Host 'Copying the installed Tesseract into the project tools folder...'
    New-Item -ItemType Directory -Force -Path $TessDir | Out-Null
    $systemDir = Split-Path $system
    & robocopy $systemDir $TessDir /E /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -gt 7) { throw "Could not copy Tesseract from $systemDir" }
  }
}

if (-not (Test-Path $TessExe)) {
  Write-Host 'Downloading the official UB Mannheim installer from GitHub...'
  $api = Invoke-RestMethod 'https://api.github.com/repos/UB-Mannheim/tesseract/releases/latest'
  $asset = $api.assets | Where-Object { $_.name -match 'w64-setup.*\.exe$' } | Select-Object -First 1
  if (-not $asset) { throw 'Could not find the Windows Tesseract installer asset.' }
  $installer = Join-Path $env:TEMP $asset.name
  Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $installer
  New-Item -ItemType Directory -Force -Path $TessDir | Out-Null
  Start-Process -FilePath $installer -ArgumentList "/S", "/D=$TessDir" -Wait
}

if (-not (Test-Path $TessExe)) {
  $nested = Get-ChildItem -Path $TessDir -Filter 'tesseract.exe' -Recurse -File | Select-Object -First 1
  if ($nested) {
    $nestedDir = Split-Path $nested.FullName
    & robocopy $nestedDir $TessDir /E /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -gt 7) { throw "Could not normalize the Tesseract folder." }
  }
}

if (-not (Test-Path $TessExe)) { throw "Tesseract was not installed in $TessDir" }

$tessdata = Join-Path $TessDir 'tessdata'
New-Item -ItemType Directory -Force -Path $tessdata | Out-Null
foreach ($lang in @('eng','ara','fra')) {
  $target = Join-Path $tessdata "$lang.traineddata"
  if (-not (Test-Path $target)) {
    Invoke-WebRequest -Uri "https://github.com/tesseract-ocr/tessdata/raw/main/$lang.traineddata" -OutFile $target
  }
}

& $TessExe --version | Select-Object -First 1
Write-Host "Tesseract ready: $TessExe" -ForegroundColor Green
Write-Host "Python ready: $venvPython" -ForegroundColor Green
Write-Host 'Run run_windows.bat next.' -ForegroundColor Green
