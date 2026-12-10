# Build the library and run Clover with llama-server

Use this guide on macOS or Linux to build the `llama` shared library and serve a Clover GGUF through a local OpenAI-compatible API. Run the commands from the repository root and keep the server running while you test it.

## 1. Install the build tools

Reuse installed tools where available. You need Git, CMake, a C++17 compiler, Make or Ninja, and curl.

- **macOS:** Run `xcode-select -p` to check for the developer tools. If missing, run `xcode-select --install` and wait for the installer to finish. They supply the compiler, Git, and Make. Install CMake with `brew install cmake`, or use the [CMake macOS distribution](https://cmake.org/download/) and its **Tools → How to Install For Command Line Use** instructions. Verify with `cmake --version`.
- **Ubuntu or Debian:** Run `sudo apt-get update`, then `sudo apt-get install -y build-essential cmake git curl ca-certificates`.
- **NVIDIA on Linux:** Check both `nvidia-smi` (driver and GPU) and `nvcc --version` (CUDA compiler). If either fails, set up the driver or toolkit for the host distribution before choosing the CUDA build. [NVIDIA installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html)

If you already have this checkout, use it. For a fresh checkout, run:

```sh
git clone https://github.com/DiffuSpace/dllm.cpp.git
cd dllm.cpp
```

## 2. Compile the library and server

Choose **one** configure command for the host. Use a fresh build directory when switching backends.

**Apple Silicon with Metal**

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_UI=OFF -DGGML_METAL=ON
```

**Linux with NVIDIA CUDA**

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_UI=OFF -DGGML_CUDA=ON
```

**CPU only**

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_UI=OFF -DGGML_METAL=OFF -DGGML_CUDA=OFF
```

Build the two targets and check the executable before downloading weights:

```sh
cmake --build build --config Release --parallel 4 --target llama llama-server
build/bin/llama-server --version
build/bin/llama-server --list-devices
```

The library is `build/bin/libllama.dylib` on macOS or `build/bin/libllama.so` on Linux. For a GPU build, confirm that the device list includes the intended accelerator. A CPU-only build can report an empty accelerator list. [Link the library from C++](docs/development/library.md)

## 3. Select a model

If the user already has a full Clover GGUF with self-speculative draft weights, set `MODEL` to that file and skip the download. The `models/ggml-vocab-*.gguf` files in the checkout contain tokenizer fixtures only.

Otherwise, check free space with `df -h .` and download the Q4_0 file (19.6 GB). Allow additional memory at runtime for the context and compute buffers. The commands below resume an interrupted download and move the file into place after curl succeeds. [Published GGUF files and sizes](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview-GGUF/tree/main)

```sh
MODEL=models/Clover-35B-A3B-Preview-Q4_0.gguf
mkdir -p models
curl -fL --retry 3 -C - -o "$MODEL.part" \
  "https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview-GGUF/resolve/main/${MODEL##*/}" &&
  mv "$MODEL.part" "$MODEL"
```

## 4. Start llama-server and verify a response

Use the same shell where you set `MODEL`. For Metal or CUDA, run the following command. On a discrete NVIDIA GPU with 16 GB of VRAM, add `--cpu-moe` to place routed expert weights in system RAM. Apple Silicon shares memory between the CPU and GPU, so size the model and buffers against available unified memory. For CPU-only inference, replace `-ngl 99` with `--device none -ngl 0`.

```sh
build/bin/llama-server -m "$MODEL" --alias clover \
  --spec-type self -np 1 -ngl 99 -c 4096 \
  --host 127.0.0.1 --port 8080
```

In a second shell, check readiness. While the model loads, the server can return HTTP 503. Proceed once it returns HTTP 200 with `{"status":"ok"}`. If the process exits, inspect the startup log.

```sh
curl -i http://127.0.0.1:8080/health
```

Send one greedy chat request and check that `choices[0].message.content` contains a reply:

```sh
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"clover","messages":[{"role":"user","content":"What is 2 + 2?"}],"temperature":0,"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
```

Give the user the API base URL `http://127.0.0.1:8080/v1` and model ID `clover`. To stop the server, press Ctrl-C in its terminal. [Server API](docs/server.md) · [Troubleshooting](docs/troubleshooting.md)
