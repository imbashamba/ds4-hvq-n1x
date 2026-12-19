# RTX Spark N1X on Windows 11 ARM64

Use the `n1x` branch. The [Quick start](../../README.md#quick-start) runs
DeepSeek V4.1 Flash 1214 hVQ locally. The [Windows build](build.ps1)
targets native ARM64 and CUDA `sm_121a`. It runs directly in PowerShell.

## Build prerequisites

| Component | What to install |
|---|---|
| Windows and GPU | Windows 11 ARM64 on RTX Spark N1X with its NVIDIA driver. Check the GPU with `nvidia-smi`. |
| Shell and Git | ARM64 PowerShell 7 (`pwsh`) and Git on PATH. Use a short checkout path to leave room for nested build directories. |
| Visual Studio | Desktop development with C++, ARM64 MSVC tools, Windows SDK, C++ Clang tools for Windows (LLVM), C++ CMake tools for Windows (CMake and Ninja), and vcpkg. Install these in the same VS instance. |
| CUDA | [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) **13.5 for Windows ARM64**, including NVCC, headers, cuBLAS and the runtime. Point `CUDA_PATH` at the toolkit root. Check the architecture-specific paths below. |
| Rust | Native `aarch64-pc-windows-msvc` compiler and Cargo. With rustup, use the [repository toolchain](../../rust-toolchain.toml) from the checkout. |

The test machine ran Windows 11 26H1 (build 28000), NVIDIA driver
621.47, CUDA 13.5.79, Visual Studio 18, PowerShell 7.7.1 and standalone
Rust 1.100.1. These are observed versions. The repository pins Rust
1.100.0 for rustup.

### Check the installation

From the repository root in ARM64 PowerShell 7, check the host, driver
and toolkit. The CUDA version in the driver banner alone does not verify
which compiler the build will use.

```powershell
[System.Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture
git --version
rustc -Vv
cargo --version
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
if (!$env:CUDA_PATH) { throw 'Set CUDA_PATH to the ARM64 CUDA 13.5 toolkit root' }
& "$env:CUDA_PATH\bin\nvcc.exe" --version
foreach ($file in 'include\cuda.h','bin\arm64','lib\arm64\cuda.lib','lib\arm64\cudart.lib','lib\arm64\cublas.lib') {
    if (!(Test-Path (Join-Path $env:CUDA_PATH $file))) { throw "Missing CUDA component $file" }
}
```

Expect `Arm64`, a Rust host of `aarch64-pc-windows-msvc`, an RTX Spark
N1X GPU and NVCC release 13.5. The following check locates the same VS
installation as the build. CMake and Ninja can live inside Visual Studio.

```powershell
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.ARM64 -property installationPath
if (!$vs) { throw 'Install the Visual Studio ARM64 C++ tools' }
$tools = 'Common7\IDE\CommonExtensions\Microsoft\CMake'
foreach ($file in 'VC\Auxiliary\Build\vcvarsarm64.bat','VC\Tools\Llvm\ARM64\bin\clang.exe',
                  'VC\Tools\Llvm\ARM64\bin\clang-cl.exe','VC\vcpkg\vcpkg.exe',
                  "$tools\CMake\bin\cmake.exe","$tools\Ninja\ninja.exe") {
    if (!(Test-Path (Join-Path $vs $file))) { throw "Missing Visual Studio component $file" }
}
```

## Build and smoke test

```powershell
.\ds4-n1x.ps1 build -Profile ds41f
```

The script loads the ARM64 developer environment and installs
[`mman` and `pthreads`](vcpkg.json) for `arm64-windows`. Allow network
access on the first build for Cargo, vcpkg and the [pinned llama.cpp
source](update-llama-source.ps1) used by the [separate GGUF helper](build-gguf.ps1).
The smoke checks exercise the hosts, shard mapping and CUDA VQ kernels
with repository fixtures. They require no checkpoint.

The hVQ release includes `target\n1x\ds4-bench.exe` and
one server, `target\n1x-pager\ds4-server.exe`. This executable handles
both paged and resident hVQ. A full source build also produces the legacy
hosts and `ds4.exe` in `target\n1x`. The release uses `ds4-n1x.ps1 run`
for prompts and excludes the standalone CLI and its llama.cpp dependencies.
Keep the generated DLLs beside the executables. Use a full build after
changing C, CUDA, headers or toolkit versions. `-Relink` reuses old objects.

## 1214 hVQ performance settings

The launcher defaults to `-DSparkVerify 0`. On sampled text the
[adaptive scheduler](../../docs/benchmarks/ds41-hvq-n1x-bench-2026-12-18/adaptive.md)
chooses two, three or five proposals. Median decode rose from 28.75 to
34.40 tok/s. Set `$env:DS41_N1X_ADAPTIVE='0'` before starting a fresh
server for the previous automatic policy. Remove the override with
`Remove-Item Env:DS41_N1X_ADAPTIVE`. A positive `-DSparkVerify` pins
the width and takes precedence. Greedy decoding is unchanged.

The [kernel comparison](../../docs/benchmarks/ds41-hvq-n1x-bench-2026-12-18/decode.md)
uses the previous policy. Set `DS41_N1X_Q4K_PIPE=0` and
`DS41_N1X_FP8_PAIR=0` to disable the decode optimizations independently
of scheduling.
Run `pwsh -NoProfile -File native/windows/test-hvq-launch.ps1` in a
source checkout to check defaults and overrides without loading weights.

Expert prefill has a separate precision setting. Set both variables in
PowerShell before starting the server. Compare the two aligned rows to
isolate precision. FP8 prefill can change generated text.

| Prefill | `$env:DS41_N1X_STREAM_VQ` | `$env:DS4_DS41_VQ_FP8` |
|---|---:|---:|
| Flat BF16 (default) | 0 | 0 |
| Aligned BF16 | 1 | 0 |
| FP8 on eligible aligned layers | 1 | 1 |

For a [standalone 1214 hVQ sweep](../../docs/benchmarks/ds41-hvq-n1x-bench-2026-12-18/README.md),
stop the server and run `ds4-bench.exe` with `--prompt-file` and
`--engram-dir`. It measures full prefill at each size. The launcher's
`bench` command instead sends HTTP requests to the running server.

## hVQ weight paging

The source launcher enables ExpertPager for flat `ds41f` and
`ds41f-1214-hVQ` starts. It reloads evicted experts from the same GGUF.
This leaves more room for other apps and parked chats at the cost of
extra reads. The model ID, port and OpenCode configuration stay the same.

```powershell
.\ds4-n1x.ps1 start -Profile ds41f
.\ds4-n1x.ps1 status -Profile ds41f
```

Check `ExpertPager`, `Executable` and `ServerLog` in the status output.
To keep weights resident, stop the server and run
`.\ds4-n1x.ps1 start -Profile ds41f -ExpertPager:$false`.
Aligned prefill (`DS41_N1X_STREAM_VQ=1`) automatically selects the
resident mode. For a pager-only rebuild after a full native build,
stop the server and run `.\ds4-n1x.ps1 build -Profile ds41f -ExpertPager`.

### Choose how much GPU memory to leave free

Set **`-GpuReserveMiB`**. For a 4 GiB reserve, run

```powershell
.\ds4-n1x.ps1 start -Profile ds41f -GpuReserveMiB 4096
.\ds4-n1x.ps1 status -Profile ds41f
```

The target is **dedicated plus shared GPU capacity minus the reserve**.
On a 113,904 MiB adapter, the default 3,584 MiB reserve gives a
110,320 MiB usage ceiling. Check `GpuCapacityMiB`, `GpuReserveMiB` and
`GpuCeilingMiB` while running. The engine measures usage across apps
and adjusts the amount of offloaded weight as demand changes.

Windows RAM has a separate safeguard. `-RamReserveMiB` defaults to
3,584 MiB for both physical RAM and commit headroom. The tighter
constraint wins. Set either reserve to zero to disable that check.
Set both to zero for a fixed initial offload.

### Advanced paging controls

The pager initially releases up to 3,072 MiB, reduced for smaller
positive GPU reserves or smaller explicit limits. With six layers it
can release up to 5,120 MiB **in total**, including the initial amount.
Whole expert spans can cause rounding. GPU reserves above 5 GiB
automatically select additional layers, up to 15. More layers can
increase overhead. The engine protects current selections and keeps
capacity for one full layer, so a reserve can exceed what it can free.

For controlled tests, `-PagerLayers` pins the layer count (2–15),
`-ReclaimMiB` sets the initial offload and `-ReclaimLimitMiB` sets
the total limit. The limit must cover the initial offload and cannot
exceed 1,024 MiB × (layers − 1). `-ParkingLimitMiB` independently limits
parked histories to 768–4,096 MiB, default 1,280 MiB.

On a four-slot launch with a reserve enabled, the engine checks available
space at each request boundary. It may keep more than 768 MiB of parked
checkpoints when the tighter reserve and remaining weight release
allow it. Extra retention cancels pending weight regrowth. The engine
keeps half the physical RAM above the 2 GiB floor for transient work.
The parking ceiling is a limit on retained buffers, never a request to
allocate that amount up front.

The owner can release weights during inference and while idle, then
restore them on demand. Reserves are soft targets. Long GPU operations,
whole-span rounding or an exhausted pool can leave less headroom.
The maximum context length stays unchanged. Use
`python native/windows/hvq_context_cache.py` on a fresh server to check
a local tool call and two large chats. The test sends synthetic history
and can take several minutes. For two 64K and two 128K histories,
run the following on a fresh server. The test reports misses as well
as hits and checks the answers after switching and editing.

```powershell
python native/windows/hvq_context_cache.py --four-chats --edits
```

See the [measurements and engine settings](../../docs/evidence/experiments/n1x-1214-hvq-vmm.md)
for the fixed-budget comparison, raw counters and offline route replay.

## Run prerequisites

Use the ARM64 CUDA runtime and cuBLAS under `$env:CUDA_PATH\bin\arm64`,
the ARM64 MSVC runtime and the generated DLLs in `target\n1x`.
The [launcher](../../ds4-n1x.ps1) adds the CUDA directory to the child
process's PATH. To check the executable directly in the current shell, run

```powershell
$env:Path = "$env:CUDA_PATH\bin\arm64;$env:Path"
.\target\n1x-pager\ds4-server.exe --version
```

The [four assembled 1214 files](../../README.md#deepseek-v41-flash-1214-hvq)
occupy about **296 GiB** on disk. Allow additional space for the build
and any unassembled parts. Keep the Engram shards on fast local storage.
Compare the [published sizes and SHA-256 values](../../docs/evidence/experiments/deepseek41-1214-spark-2026-12-15.md#artifact)
if you have other checkpoints with the same filenames.

The measured system has 128 GB of unified memory and a 96 GiB GPU
partition. The base file alone is 105.8 GiB. Close other large consumers
before launch and leave room for Windows, KV state and CUDA workspaces.
Engram reads come from disk and the Windows file cache. A prompt can run
out of memory well below the checkpoint's maximum length.

## Troubleshooting

| Symptom | Check |
|---|---|
| NVCC or the linker cannot find CUDA | Check `CUDA_PATH`, the ARM64 import libraries and the SDK above. Reopen PowerShell after installing tools. |
| Server exits before discovery | Check `ServerLog` from `.\ds4-n1x.ps1 status -Profile ds41f`, the four model files, free memory and port 8081. |
| Wrong model in the client | Compare `(Invoke-RestMethod http://127.0.0.1:8081/v1/models).data.id` with `DeepSeek-V4.1-Flash-1214-hVQ`. Pass the full profile on start and select that model in OpenCode. |
| Slow first response | Time startup and the first real prompt separately. Deferred loading and a full prefill can both add latency. Compare with an exact resend using `bench`. |

See [hVQ settings](hvq-settings.md), [benchmark instructions](../../docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/README.md#reproduction)
and the [older Windows profiles](../../docs/evidence/experiments/n1x-legacy-profiles.md).
