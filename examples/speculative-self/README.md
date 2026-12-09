# Masked-block self-speculation

Use `llama-speculative-self` to compare decoding policies on one sequence. Masked drafting requires a full Clover GGUF with its mask token and trained draft weights.

```sh
cmake --build build --target llama-speculative-self
build/bin/llama-speculative-self -m model.gguf -p 'Prove that the sum of two odd numbers is even.' -n 64
```

## Choose a decoding policy

| Setting | Runner default | RTX 5070 Ti benchmark |
| --- | --- | --- |
| `SPEC_SELF_WIDTH` | `16` (pending token + 15 proposals) | `16` |
| `SPEC_SELF_VERIFY_EXPERTS` | `0` (model default) | `6` |
| `SPEC_SELF_ACCEPTANCE` | `greedy` | `entropy` |
| `SPEC_SELF_ROLLBACK` | `0` (restore and replay) | `1` (retain state for rollback) |

- **Autoregressive baseline.** Set width to `0`.
- **Greedy verification.** Accept a proposal when it matches the verifier’s top token.
- **Entropy verification.** Accept when the proposal probability reaches `min(0.9, 0.6 * exp(-entropy))`. The output can differ from greedy decoding.
- **Expert count.** Drafting uses the checkpoint setting (eight for Clover-35B). The verifier can use fewer experts.

## Supply inputs and save results

- **Text prompt.** Pass `-p` to print generated text. Set `SPEC_SELF_RESULTS` to save token IDs, accepted lengths, and timings.
- **Tokenized prompts.** Point `SPEC_SELF_REQUESTS` to a JSON array such as `[{"tokens":[1,2,3],"request":{"max_tokens":32}}]`.
- **Batch output.** Each request produces one JSON result line on stdout or in `SPEC_SELF_RESULTS`.

## Set response penalties

- Counts use committed output. Prompt tokens and rejected proposals never increment them.
- Example settings: `--repeat-penalty 1.05 --presence-penalty 0.9 --frequency-penalty 0`.
- Clover self mode defaults think-end and length biases to 10. Other models and width zero default both to zero.
- Explicit bias flags override defaults, including in width-zero runs after the first prefill sample. [Ramp settings and defaults](../../docs/response-penalties.md)

## Compare two runs

From the repository root, run the same prompt at widths 0 and 16. This comparison uses greedy verification, the checkpoint’s expert count, and zero dynamic biases.

```sh
model=models/clover-Q4_K_M.gguf
prompt='Prove that the sum of two odd numbers is even.'
results=$(mktemp -d)
for width in 0 16; do
    SPEC_SELF_WIDTH="$width" SPEC_SELF_VERIFY_EXPERTS=0 \
    SPEC_SELF_ACCEPTANCE=greedy SPEC_SELF_ROLLBACK=0 \
    SPEC_SELF_RESULTS="$results/$width.json" \
        build/bin/llama-speculative-self -m "$model" -p "$prompt" -n 128 \
            --spec-self-think-end-bias 0 --spec-self-length-bias 0
done
```

Read both results from the same shell.

```sh
python3 - "$results" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
outputs = []
for width in (0, 16):
    run = json.loads((root / f"{width}.json").read_text())
    outputs.append(run["tokens"])
    times = run["times"]
    if len(times) > 1 and times[-1] > times[0]:
        rate = (len(times) - 1) / (times[-1] - times[0])
        print(f"Width {width} generated {rate:.2f} tokens/s after the first token")
    if run["drafted"]:
        print(f'Accepted {run["accepted"]} of {run["drafted"]} proposals')
print("Same output token IDs:", outputs[0] == outputs[1])
PY
```

- **Same token IDs?** Check whether the runs generated the same answer.
- **More accepted proposals?** Check whether they also improved emitted tokens per second.
- **Serving chat?** Measure first-token latency and queue time separately. [Performance guide](../../docs/performance.md)
- **Repeating a benchmark?** Use the same tokenized prompts, quantization, and cache layout.
