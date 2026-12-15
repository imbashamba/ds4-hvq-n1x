$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../../..").Path
$out = (New-Item -ItemType Directory -Force "$root/target/stc-test").FullName
$vswhere = Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.ARM64 -property installationPath
if (!$vs) { throw 'Install ARM64 MSVC' }
$setup = Join-Path $vs 'VC/Auxiliary/Build/vcvarsarm64.bat'
$vars = & cmd.exe /d /c ('call "{0}" >nul && set' -f $setup)
if ($LASTEXITCODE) { throw 'ARM64 environment setup failed' }
foreach ($line in $vars) {
    if ($line -match '^([^=]+)=(.*)$') {
        [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process')
    }
}
Push-Location $out
try {
    & rustc --edition 2021 --crate-type cdylib -O "$PSScriptRoot/codec.rs" -o codec.dll
    if ($LASTEXITCODE) { throw 'Rust STC decoder build failed' }
    & "$env:CUDA_PATH/bin/nvcc.exe" -arch=sm_121a -std=c++17 -O3 '-Xcompiler=/MD,/O2,/Zc:preprocessor' --shared "$PSScriptRoot/kernels.cu" -lcublas -o stc.dll
    if ($LASTEXITCODE) { throw 'CUDA STC decoder build failed' }
    & cargo build --locked --release --manifest-path "$PSScriptRoot/Cargo.toml" --target-dir "$root/target/stc-build"
    if ($LASTEXITCODE) { throw 'Native STC host build failed' }
    Copy-Item -LiteralPath "$root/target/stc-build/release/ds4-stc.exe" -Destination $out -Force
} finally {
    Pop-Location
}
