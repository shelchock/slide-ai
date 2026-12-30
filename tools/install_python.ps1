# Slide AI: installs a private Python in .\python (nothing is installed on the system, no administrator rights).
#   - the "embeddable" Python of python.org (a zip, checked against its SHA-256),
#   - pip, then the packages of requirements.txt (numpy, numba, lupa).
# Run by install.bat (and by AI_slide.bat / build_maps.bat the first time, or when a package is missing). -Dev also installs the test packages.
param([switch]$Dev)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$root = Split-Path -Parent $PSScriptRoot
$dir = Join-Path $root 'python'
$exe = Join-Path $dir 'python.exe'
$version = '3.12.10'
# SHA-256 of python-3.12.10-embed-amd64.zip as served by python.org on 2026-11-11 (to change with $version)
$zipSha256 = '4ACBED6DD1C744B0376E3B1CF57CE906F9DC9E95E68824584C8099A63025A3C3'

function Step($text) { Write-Host ('[Slide AI] ' + $text) }

if (-not (Test-Path $exe)) {
    Step "downloading Python $version (11 MB)..."
    New-Item -ItemType Directory -Force $dir | Out-Null
    $zip = Join-Path $dir 'python-embed.zip'
    Invoke-WebRequest -UseBasicParsing -Uri "https://www.python.org/ftp/python/$version/python-$version-embed-amd64.zip" -OutFile $zip
    $hash = (Get-FileHash $zip -Algorithm SHA256).Hash
    if ($hash -ne $zipSha256) {
        Remove-Item $zip -Force
        throw "the downloaded Python archive is not the expected one (SHA-256 $hash)"
    }
    Expand-Archive -Path $zip -DestinationPath $dir -Force
    Remove-Item $zip -Force
}

# The embeddable Python only looks for modules where this file says: its own library, the packages installed below,
# and the folder of Slide AI (one level up).
$pth = Get-ChildItem $dir -Filter 'python*._pth' | Select-Object -First 1
$zipName = (Get-ChildItem $dir -Filter 'python*.zip' | Select-Object -First 1).Name
Set-Content -Path $pth.FullName -Encoding ascii -Value @($zipName, '.', 'Lib\site-packages', '..', 'import site')

$env:PYTHONNOUSERSITE = '1'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
# (from here on only programs are run: their exit code tells a failure, not what they write to the error stream)
$ErrorActionPreference = 'Continue'
if (-not (Test-Path (Join-Path $dir 'Lib\site-packages\pip'))) {
    Step 'installing pip...'
    $getPip = Join-Path $dir 'get-pip.py'
    try { Invoke-WebRequest -UseBasicParsing -Uri 'https://bootstrap.pypa.io/get-pip.py' -OutFile $getPip }
    catch { Write-Host "pip could not be downloaded: $_"; exit 1 }
    & $exe $getPip --no-warn-script-location --quiet
    if ($LASTEXITCODE -ne 0) { Write-Host 'pip could not be installed'; exit 1 }
    Remove-Item $getPip -Force
}

Step 'installing numpy and numba (about 150 MB)...'
$req = @('-r', (Join-Path $root 'requirements.txt'))
if ($Dev -and (Test-Path (Join-Path $root 'requirements-dev.txt'))) { $req += @('-r', (Join-Path $root 'requirements-dev.txt')) }
& $exe -m pip install --no-warn-script-location --only-binary=:all: --quiet @req
if ($LASTEXITCODE -ne 0) { Write-Host 'the packages could not be installed'; exit 1 }

Step 'preparing the planner (compiled once for this computer, about a minute)...'
& $exe (Join-Path $root 'tools\warmup.py')
if ($LASTEXITCODE -ne 0) { Write-Host 'the planner could not be prepared'; exit 1 }
Step 'ready.'
exit 0
