<p align="center">
  <a href="https://diffuspace.ai/">
    <img src="https://assets.diffuspace.ai/brand/logofull.svg" alt="DiffuSpace" width="360" />
  </a>
</p>

<h1 align="center">dllm.cpp</h1>

<p align="center"><b>Bringing diffusion language models to local devices.</b></p>

<p align="center">
  <a href="https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview">🤗 Model</a> ·
  <a href="https://github.com/DiffuSpace/Clover-35B-A3B-Preview">Clover</a> ·
  <a href="https://diffuspace.ai/blog/clover-35b/">Introduction</a> ·
  <a href="docs/README.md">Documentation</a>
</p>

## Why dllm.cpp?

We want to make diffusion language models practical on the devices people already use: personal computers, consumer GPUs, and compact local AI systems. Running locally gives developers control over their data and deployment, and lets applications work without sending each request to a hosted model.

**dllm.cpp** brings [DiffuSpace's Clover](https://github.com/DiffuSpace/Clover-35B-A3B-Preview) to C++ and GGUF. Built on llama.cpp-omni and [llama.cpp](https://github.com/ggml-org/llama.cpp), it combines Clover's diffusion capabilities with quantized weights, Metal and CUDA backends, and flexible CPU/GPU weight placement. Our goal is to help move diffusion models from research into everyday on-device applications.

### Clover and self-speculative decoding

[Clover-35B-A3B-Preview](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview) is a text-only mixture-of-experts model with 35B total parameters and approximately 3B active parameters per token. Its block diffusion training lets it propose multiple tokens within a masked block.

dllm.cpp uses this capability for **self-speculative decoding**: Clover drafts a block, verifies the proposals, and commits an accepted prefix before continuing. The same model supplies both passes, so deployment does not require a separate draft model. GGUF quantization and weight placement make it possible to work within different device memory budgets.

## Quick Start

The commands below use a macOS or Linux shell. You will need Git, CMake, a C++17 compiler, and Make or Ninja. On macOS, install the Xcode Command Line Tools. NVIDIA builds need a CUDA toolkit and compatible driver.

### 1. Build

```sh
git clone https://github.com/DiffuSpace/dllm.cpp.git dllm.cpp
cd dllm.cpp
```

Choose one backend:

```sh
# Apple Silicon: Metal is enabled by default.
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF

# NVIDIA: use this configure command instead.
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DGGML_CUDA=ON
```

Then build the server and quantizer:

```sh
cmake --build build --config Release --parallel --target llama-server llama-quantize
build/bin/llama-server --list-devices
```

See the [build guide](docs/build.md) for backend options.

### 2. Get a Clover GGUF

Download a ready-to-use model from our [Clover-35B-A3B-Preview-GGUF repository](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview-GGUF). For example, download Q4_0:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install huggingface_hub

hf download Diffuspace/Clover-35B-A3B-Preview-GGUF \
  Clover-35B-A3B-Preview-Q4_0.gguf --local-dir models
```

You can also export and quantize your own GGUF from the [original checkpoint](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview) using this repository.

<details>
<summary>Export your own GGUF</summary>

Using the Python environment above:

```sh
python -m pip install -r requirements/requirements-convert_hf_to_gguf.txt
hf download Diffuspace/Clover-35B-A3B-Preview --local-dir models/Clover-35B-A3B-Preview

python convert_hf_to_gguf.py models/Clover-35B-A3B-Preview \
  --outtype bf16 --outfile models/clover-bf16.gguf

build/bin/llama-quantize models/clover-bf16.gguf \
  models/Clover-35B-A3B-Preview-Q4_0.gguf Q4_0
```

Allow disk space for the checkpoint, BF16 export, and quantized copy. For Q4_K_M, use `models/Clover-35B-A3B-Preview-Q4_K_M.gguf` as the quantizer output and `Q4_K_M` as its last argument. See [model preparation](docs/models.md) for more details.

</details>

### 3. Start a local server

On a device with enough GPU-accessible memory for the quantized weights and inference state:

```sh
build/bin/llama-server \
  -m models/Clover-35B-A3B-Preview-Q4_0.gguf --alias clover \
  --spec-type self -np 1 -ngl 99 -c 4096 \
  --host 127.0.0.1 --port 8080
```

For a 16 GB GPU, add `--cpu-moe` to keep routed expert weights in system RAM. See the [device table](#devices-and-starting-configurations) below before choosing weight placement.

In another terminal, wait for `/health` to return `{"status":"ok"}`, then send a request:

```sh
curl -sS http://127.0.0.1:8080/health

curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"clover","messages":[{"role":"user","content":"Explain how a diffusion language model generates text."}],"temperature":0,"max_tokens":1024,"chat_template_kwargs":{"enable_thinking":false}}'
```

The reply is in `choices[0].message`. The server exposes an OpenAI-compatible API at `http://127.0.0.1:8080/v1`; self-speculative serving uses greedy sampling (`temperature=0`) and processes one active request at a time. See the [HTTP guide](docs/server.md) for streaming and client integration.

## Devices and starting configurations

We have run Clover on Apple M5 Pro, RTX 5070 Ti, DGX Spark, and RTX Spark systems. **w** is the block size, including the pending token; **e** is the number of routed experts per token used by the verifier.

| Platform | Memory | Backend | Suggested GGUF |
| --- | --- | --- | --- |
| Apple M5 Pro, 16-core GPU | 48 GiB unified memory on our tested Mac | Metal | Q4_0 |
| NVIDIA GeForce RTX 5070 Ti | 16 GB dedicated VRAM, plus system RAM | CUDA | Q4_K_M |
| NVIDIA DGX Spark / RTX Spark | Unified memory: DGX Spark 128 GB configuration; RTX Spark up to 128 GB, depending on system | CUDA | Q4_0 or Q4_K_M |

1. **Decoding settings.** We recommend **w=16, e=8 with exact decoding** as the starting configuration. In the [standalone runner](examples/speculative-self/README.md), set `SPEC_SELF_WIDTH=16`, `SPEC_SELF_VERIFY_EXPERTS=8`, `SPEC_SELF_ACCEPTANCE=greedy` (exact token matching), and `SPEC_SELF_ROLLBACK=1`. The Quick Start's `--spec-type self` enables the provided HTTP server configuration: **w=16, e=6 with Clover's coreset path and entropy-threshold acceptance**. The `SPEC_SELF_*` settings apply to the standalone runner, not the HTTP server.
2. **CPU offload for 16 GB GPUs.** GPUs such as the RTX 5070 Ti need CPU offload for these Clover GGUFs. Add `--cpu-moe` to the server command to keep routed expert weights in system RAM while placing the remaining layers on the GPU with `-ngl 99`.
3. **Repetitive responses.** If some tasks produce excessive repetition, adjust penalty parameters such as `--repeat-penalty` and `--presence-penalty`. These adjustments may affect generation speed. See [response controls](docs/response-penalties.md) for the available settings.

## Learn More

- [Documentation index](docs/README.md)
- [Model preparation](docs/models.md) and [HTTP API](docs/server.md)
- [Response controls](docs/response-penalties.md)
- [Architecture and source map](docs/development/architecture.md)
- [Clover model and background](https://github.com/DiffuSpace/Clover-35B-A3B-Preview)

## License and Acknowledgments

dllm.cpp is distributed under the [MIT license](LICENSE). Clover model weights are distributed separately under [Apache-2.0](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview/blob/main/LICENSE).

We thank the llama.cpp-omni, [llama.cpp](https://github.com/ggml-org/llama.cpp), and [GGML](https://github.com/ggml-org/ggml) communities for the foundations that make local model deployment possible.
