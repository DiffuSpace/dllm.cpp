# Prepare model weights

Start with a full Clover GGUF. It contains the tokenizer, architecture settings, and inference weights. Self mode also requires the mask token and trained draft weights.

## Convert the published checkpoint

1. Download the configuration, tokenizer, and weight shards to `models/Clover-35B-A3B-Preview-1024`. [Checkpoint](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview-1024)
2. Allow disk space for three copies in different formats: the original checkpoint, BF16 export, and quantized GGUF.
3. From the repository root, install the conversion dependencies and run this checkout’s [Clover exporter](../conversion/clover.py).

```sh
python3.11 -m venv .venv
. .venv/bin/activate

python -m pip install -r requirements/requirements-convert_hf_to_gguf.txt

python convert_hf_to_gguf.py models/Clover-35B-A3B-Preview-1024 \
    --outtype bf16 --outfile models/clover-bf16.gguf

build/bin/llama-quantize models/clover-bf16.gguf models/clover-Q4_K_M.gguf Q4_K_M
```

Note:
- To produce Q4_0, reuse the BF16 file with `Q4_0` and a new output filename. [Quantizer options](../tools/quantize/README.md)
- When comparing decoding modes, keep the quantized file fixed. Different weights can change the proposed tokens.

## Verify the artifact at the point of use

1. Launch the [self-speculative server](server.md#start-a-server) with your GGUF.
2. Wait for `/health` to return `{"status":"ok"}`.

Self-mode startup checks mask and draft support, enough experts for verification, and enough batch and microbatch capacity for the block. An autoregressive load skips these checks.

Related: [Model capability](../src/models/clover-moe.cpp) · [Startup checks](../tools/server/server-context.cpp)

## When a benchmark uses an expert pack

Some device recipes store routed experts separately from the remaining weights. Keep these artifacts together:

- **Stripped GGUF** — tokenizer, metadata, and non-expert weights.
- **Expert directory** — `manifest.json` and one binary file per extracted layer.

Start with a single full quantized GGUF and a fresh output directory. Extract the experts, verify their metadata, then write the stripped model.

```sh
python tools/moe/experts.py extract --model models/clover-Q4_K_M.gguf --out-dir models/clover-experts

python tools/moe/experts.py verify --model models/clover-Q4_K_M.gguf --experts models/clover-experts --metadata-only

python tools/moe/strip_experts.py --model models/clover-Q4_K_M.gguf \
    --experts models/clover-experts --out models/clover-nonexperts.gguf
```

Note:
- `--metadata-only` checks tensor names, dimensions, types, and byte counts against the original. [Pack writer](../tools/moe/experts.py)
- Load the pair with `-m models/clover-nonexperts.gguf --moe-experts models/clover-experts`. [Pack loader](../src/llama-moe-experts.cpp)
- Keep the full GGUF until the stripped model loads and generates output with the expert pack.
