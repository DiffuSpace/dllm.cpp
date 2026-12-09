# Build and verify the binaries

Run from the repository root on macOS or Linux. You need CMake, a C++17 compiler, and Make or Ninja. Model weights are optional for these checks.

## Select a backend

Use one configure command. To keep several builds, give each its own build directory.

| Machine | Configure |
| --- | --- |
| Apple Silicon (Metal by default) | `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF` |
| NVIDIA on Linux | `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DGGML_CUDA=ON` |
| CPU only | `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DGGML_METAL=OFF -DGGML_CUDA=OFF` |

- CUDA needs a working CUDA compiler for the build and a compatible driver for inference.
- These commands disable the embedded UI. The HTTP API remains available. [Build options](../CMakeLists.txt) · [Backend options](../ggml/CMakeLists.txt)

## Compile the tools you will use

```sh
cmake --build build --config Release --parallel --target llama-server llama-quantize llama-speculative-self
build/bin/llama-server --help
build/bin/llama-speculative-self --help
```

| Binary | Purpose | Quick check |
| --- | --- | --- |
| `llama-server` | Serve HTTP requests | Help lists `self` under `--spec-type`. |
| `llama-speculative-self` | Measure individual rounds | Help lists `SPEC_SELF_WIDTH`. |
| `llama-quantize` | Compress an exported GGUF | Help lists quantizations such as `Q4_K_M`. |

## Check device discovery

```sh
build/bin/llama-server --list-devices
```

1. Look for the intended accelerator in the device list.
2. At server startup, check how many layers actually offloaded. Placement depends on the model, available memory, and context size.
3. For a CPU comparison with the same binary, pass `--device none -ngl 0`.

Next, [prepare weights](models.md) or [start the server](server.md).
