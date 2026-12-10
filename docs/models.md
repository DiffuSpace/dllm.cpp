# Prepare model weights

Start with a full Clover GGUF. It contains the tokenizer, architecture settings, and inference weights. Self mode also requires the mask token and trained draft weights.

## Download or export a GGUF

Use the official [Clover Preview GGUF files](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview-GGUF). The [Quick Start](../README.md#2-get-a-clover-gguf) shows how to download a quantized file or export one from the published [Clover checkpoint](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview).

## Verify the artifact at the point of use

1. Launch the [self-speculative server](server.md#start-a-server) with your GGUF.
2. Wait for `/health` to return `{"status":"ok"}`.

Self-mode startup checks mask and draft support, enough experts for verification, and enough batch and microbatch capacity for the block. An autoregressive load skips these checks.

Related: [Model capability](../src/models/clover-moe.cpp) · [Startup checks](../tools/server/server-context.cpp)

## Use an expert pack

An expert pack stores routed experts separately from the remaining weights. Keep these artifacts together:

- **Stripped GGUF** — tokenizer, metadata, and non-expert weights.
- **Expert directory** — `manifest.json` and one binary file per extracted layer.

Start with a single full quantized GGUF and a fresh output directory. Extract the experts, verify their metadata, then write the stripped model.

```sh
python tools/moe/experts.py extract --model models/Clover-35B-A3B-Preview-Q4_K_M.gguf --out-dir models/clover-experts

python tools/moe/experts.py verify --model models/Clover-35B-A3B-Preview-Q4_K_M.gguf --experts models/clover-experts --metadata-only

python tools/moe/strip_experts.py --model models/Clover-35B-A3B-Preview-Q4_K_M.gguf \
    --experts models/clover-experts --out models/clover-nonexperts.gguf
```

Note:
- `--metadata-only` checks tensor names, dimensions, types, and byte counts against the original. [Pack writer](../tools/moe/experts.py)
- Load the pair with `-m models/clover-nonexperts.gguf --moe-experts models/clover-experts`. [Pack loader](../src/llama-moe-experts.cpp)
- Keep the full GGUF until the stripped model loads and generates output with the expert pack.
