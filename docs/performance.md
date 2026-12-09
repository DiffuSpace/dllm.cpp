# Measure decode performance

- **One answer:** compare width zero and width 16 on identical input. Measure output tokens per second.
- **Several users:** send concurrent requests. Measure queue time, time to first token, and total throughput.

## Establish a baseline

1. Fix the model file, prompt token IDs, context, and output budget. For a chat comparison, render the chat template before tokenizing. [Inspect the prompt](server.md#routes-exposed-by-this-server)
2. Compare widths with greedy verification and the model’s normal expert count. Save token IDs as well as timings. [Run the comparison](../examples/speculative-self/README.md#compare-two-runs)
3. To compare with the self-speculative server, use width 16, six verifier experts, entropy acceptance, rollback, and matching response penalties. The runner measures generation directly and excludes HTTP and queue time. [Runner settings](../examples/speculative-self/README.md)

## Read one result

| Runner field | What it measures |
| --- | --- |
| `times[0]` | Prompt processing through the first output token, after model setup. |
| `tokens`, `times` | Emitted token IDs and elapsed time at each emission. |
| `accepted_lengths` | Number of consecutive draft proposals accepted per round. |
| `draft_s`, `verify_s`, `commit_s` | Accumulated time for draft and preview-state restore, verification and token selection, and state commit, respectively. These fields exclude checkpoint creation before drafting. |
| `gpu_draft`, `gpu_verify` | Rounds with backend token selection in each pass. |

**Decode tokens/s** = `(len(tokens) - 1) / (times[-1] - times[0])` for at least two emitted tokens and a positive interval.

- For several prompts, sum the token counts after the first token and divide by the sum of their decode intervals.
- Count emitted tokens. The final round can accept more proposals than the output budget lets it emit. [Runner results](../examples/speculative-self/speculative-self.cpp)

## Interpret a performance change

- **Fewer accepted tokens per round.** Find the first differing token. Check verifier expert count, acceptance policy, and penalties.
- **Same acceptance, slower rounds.** Compare phase timings, weight placement, transfers, and backend token selection. [Backend execution](backend/execution.md)
- **Fast decoding, slow chat.** Check prompt length, first-token latency, and queue time. Self mode serves one active request.

## Record a device benchmark

Record enough information to repeat your run:

- **Build and device** — commit, backend, hardware, model file, quantization, and cache layout.
- **Workload** — prompt token IDs, input and output lengths, and concurrency.
- **Policy and results** — width, expert count, acceptance rule, penalties, and timings across repeated runs.
