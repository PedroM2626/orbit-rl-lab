param(
    [switch]$Debug,
    [switch]$Test,
    [string]$GnuBin,
    [string]$TargetDir,
    [string]$RustVersion = '1.100.0',
    # Also build the GPU batch: the simulator for the GPU and a host library that
    # carries it. One nightly compiles both, so that they lay data out alike.
    [switch]$Gpu,
    [string]$GpuToolchain = 'nightly-2026-12-09'
)
$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $workspace
$previousPath = $env:Path
$previousLinker = $env:CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER
try {
    $selectedToolchain = "$RustVersion-x86_64-pc-windows-msvc"
    # A full MSVC environment selects MSVC explicitly. Otherwise use an isolated
    # GNU toolchain without changing the user's global rustup default. Git also
    # provides link.exe, so its presence alone does not indicate MSVC.
    $hasMsvc = (Get-Command cl.exe -ErrorAction SilentlyContinue) -and
        (Get-Command link.exe -ErrorAction SilentlyContinue)
    if (-not $hasMsvc) {
        if (-not $GnuBin) {
            $GnuBin = @(
                'C:\msys64\mingw64\bin', 'C:\msys64\ucrt64\bin',
                (Join-Path $env:LOCALAPPDATA 'mario-rl\w64devkit\bin'),
                (Join-Path $env:USERPROFILE '.local\share\mario-rl-tools\w64devkit\bin')
            ) | Where-Object { Test-Path -LiteralPath (Join-Path $_ 'dlltool.exe') } |
                Select-Object -First 1
        }
        if ($gnuBin) { $env:Path = "$gnuBin;$env:Path" }
        if (-not (Get-Command dlltool.exe -ErrorAction SilentlyContinue)) {
            throw 'GNU binutils are missing (dlltool.exe). Run .\tools\setup.ps1 or pass -GnuBin <bin-folder>.'
        }
        # Rust bundles compatible CRT/unwind libraries. Its linker avoids mixing
        # these with a different MinGW runtime (e.g. w64devkit's libgcc).
        $env:CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER = 'rust-lld'
        $selectedToolchain = "$RustVersion-x86_64-pc-windows-gnu"
    }
    $installed = rustup toolchain list
    if ($LASTEXITCODE -ne 0) { throw 'rustup is unavailable' }
    if (-not ($installed | Where-Object { $_.Split(' ')[0] -eq $selectedToolchain })) {
        rustup toolchain install $selectedToolchain --profile minimal --no-self-update
        if ($LASTEXITCODE -ne 0) { throw "Could not install Rust toolchain $selectedToolchain" }
    }
    if ($Gpu) {
        $host_ = ($selectedToolchain -split '-', 2)[1]
        if ($selectedToolchain -notlike "$RustVersion-*") { $host_ = 'x86_64-pc-windows-gnu' }
        $selectedToolchain = "$GpuToolchain-$host_"
        $installed = rustup toolchain list
        if (-not ($installed | Where-Object { $_.Split(' ')[0] -eq $selectedToolchain })) {
            throw "The GPU build needs $selectedToolchain. Install it with: rustup toolchain install $selectedToolchain --profile minimal --component llvm-tools --component llvm-bitcode-linker --target nvptx64-nvidia-cuda"
        }
        if (-not $TargetDir) { $TargetDir = Join-Path $workspace 'target\gpu' }
        $deviceDir = Join-Path $workspace 'gpu\device'
        & cargo "+$selectedToolchain" build --release --locked --target nvptx64-nvidia-cuda `
            --manifest-path (Join-Path $deviceDir 'Cargo.toml')
        if ($LASTEXITCODE -ne 0) { throw 'GPU kernel build failed' }
        $env:MARIO_RL_PTX = Join-Path $deviceDir 'target\nvptx64-nvidia-cuda\release\mario_rl_device.ptx'
    }
    $toolchain = @("+$selectedToolchain")
    $targetArgs = @()
    if ($TargetDir) { $targetArgs = @('--target-dir', $TargetDir) }
    $buildArgs = @('build', '--locked') + $targetArgs
    if (-not $Debug) { $buildArgs += '--release' }
    if ($Gpu) { $buildArgs += @('--features', 'gpu') }
    & cargo @toolchain @buildArgs
    if ($LASTEXITCODE -ne 0) { throw 'Native build failed' }
    if ($Test) {
        & cargo @toolchain test --locked @targetArgs
        if ($LASTEXITCODE -ne 0) { throw 'Native tests failed' }
    }
} finally {
    $env:Path = $previousPath
    $env:CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER = $previousLinker
    Pop-Location
}
