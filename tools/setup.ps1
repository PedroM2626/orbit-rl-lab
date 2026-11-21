param([switch]$Train, [switch]$SkipBuild, [switch]$Test, [string]$TargetDir)
$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $workspace
try {
    if (-not (Get-Command rustup -ErrorAction SilentlyContinue)) {
        throw 'Install Rust from https://rustup.rs, then run setup again.'
    }
    $hasMsvc = (Get-Command cl.exe -ErrorAction SilentlyContinue) -and
        (Get-Command link.exe -ErrorAction SilentlyContinue)
    $gnuBin = @(
        'C:\msys64\mingw64\bin', 'C:\msys64\ucrt64\bin',
        (Join-Path $env:LOCALAPPDATA 'mario-rl\w64devkit\bin'),
        (Join-Path $env:USERPROFILE '.local\share\mario-rl-tools\w64devkit\bin')
    ) | Where-Object { Test-Path -LiteralPath (Join-Path $_ 'dlltool.exe') } | Select-Object -First 1
    if (-not $gnuBin) { $gnuBin = Join-Path $env:LOCALAPPDATA 'mario-rl\w64devkit\bin' }
    if (-not $hasMsvc -and -not (Test-Path -LiteralPath (Join-Path $gnuBin 'dlltool.exe'))) {
        $destination = Split-Path -Parent (Split-Path -Parent $gnuBin)
        New-Item -ItemType Directory -Path $destination -Force | Out-Null
        $archive = Join-Path $destination 'w64devkit-x64-2.11.0.7z.exe'
        Invoke-WebRequest 'https://github.com/skeeto/w64devkit/releases/download/v2.11.0/w64devkit-x64-2.11.0.7z.exe' -OutFile $archive
        $expected = '54C2BB9962E8A30C8270E34C5EFC3D5FEE579F53087FA7D435B95FBBA2AF7B2B'
        if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $expected) {
            throw 'GNU tools checksum mismatch; extraction was not started.'
        }
        # The self-extractor is a GUI executable: explicitly wait for completion.
        $process = Start-Process -FilePath $archive -ArgumentList @('-y', "-o`"$destination`"") -WindowStyle Hidden -Wait -PassThru
        if ($process.ExitCode -ne 0 -or -not (Test-Path -LiteralPath (Join-Path $gnuBin 'dlltool.exe'))) {
            throw 'Could not extract GNU binutils.'
        }
    }
    $python = Join-Path $workspace '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) {
        py -3 -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Python 3.10+ is required (https://python.org).' }
    }
    & $python -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10+ is required"'
    if ($LASTEXITCODE -ne 0) { throw 'The existing virtual environment uses an unsupported Python.' }
    $package = if ($Train) { 'python[train,import]' } else { 'python[gym,import]' }
    & $python -m pip install -e $package pillow
    if ($LASTEXITCODE -ne 0) { throw 'Python dependency installation failed.' }
    if (-not $SkipBuild) {
        & "$PSScriptRoot\build.ps1" -Test:$Test -GnuBin $gnuBin -TargetDir $TargetDir
        if ($TargetDir) {
            & $python "$PSScriptRoot\publish_native.py" --library (Join-Path $TargetDir 'release\mario_rl.dll') --root $workspace
            if ($LASTEXITCODE -ne 0) { throw 'Native library publication failed.' }
        }
        & $python examples/smoke.py --gym-check
        if ($LASTEXITCODE -ne 0) { throw 'Environment smoke test failed.' }
    }
    Write-Host 'Ready. Run .\.venv\Scripts\python.exe editor/server.py'
} finally { Pop-Location }
