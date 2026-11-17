param([switch]$Debug, [switch]$Test)
$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $workspace
try {
    $toolchain = @()
    # A full MSVC environment can use plain cargo. Otherwise use an isolated
    # GNU toolchain without changing the user's global rustup default. Git also
    # provides link.exe, so its presence alone does not indicate MSVC.
    $hasMsvc = (Get-Command cl.exe -ErrorAction SilentlyContinue) -and
        (Get-Command link.exe -ErrorAction SilentlyContinue)
    if (-not $hasMsvc) {
        $gnuBin = @('C:\msys64\mingw64\bin', 'C:\msys64\ucrt64\bin') |
            Where-Object { Test-Path -LiteralPath (Join-Path $_ 'gcc.exe') } |
            Select-Object -First 1
        if ($gnuBin) { $env:Path = "$gnuBin;$env:Path" }
        $installed = rustup toolchain list
        if (-not ($installed -match 'stable-x86_64-pc-windows-gnu')) {
            rustup toolchain install stable-x86_64-pc-windows-gnu --profile minimal
            if ($LASTEXITCODE -ne 0) { throw 'Could not install Rust GNU toolchain' }
        }
        $toolchain = @('+stable-x86_64-pc-windows-gnu')
    }
    $buildArgs = @('build')
    if (-not $Debug) { $buildArgs += '--release' }
    & cargo @toolchain @buildArgs
    if ($LASTEXITCODE -ne 0) { throw 'Native build failed' }
    if ($Test) {
        & cargo @toolchain test
        if ($LASTEXITCODE -ne 0) { throw 'Native tests failed' }
    }
} finally { Pop-Location }
