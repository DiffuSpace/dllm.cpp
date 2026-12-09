# Troubleshoot a Clover run

Check the command first, model loading second, and request settings third.

## Build or device problems

- **Missing binary or missing `self` option.** Run `build/bin/llama-server --help` from this checkout. If `--spec-type` lacks `self`, [build the local target](build.md#compile-the-tools-you-will-use).
- **Missing CUDA or Metal device.** Run `build/bin/llama-server --list-devices`. Check the CMake backend selection, then the server’s layer-offload log. [Backend configuration](build.md#select-a-backend)

## Model startup failures

- **`--spec-type self requires one slot`.** Remove `-np` or set it to one. For concurrent generation, use the [autoregressive launch](server.md#start-a-server).
- **`failed to create a context supporting the requested decode configuration`.** Check draft weights, at least six verification experts, and batch and microbatch capacities of at least 16 tokens. [Model preparation](models.md)
- **Missing expert manifest or layer file.** Pair the stripped GGUF with its matching `--moe-experts` directory, or use the full GGUF. [Expert pack layout](models.md#when-a-benchmark-uses-an-expert-pack)

## Request or output problems

- **Chat rejected in self mode.** Start with the [minimal request](server.md#send-and-stream-a-chat). Set temperature to zero and remove grammar, logit bias, and log-probability requests. [Supported penalties](response-penalties.md)
- **Second request appears stuck.** Self mode queues it while the first generates. Bound `max_tokens` or use autoregressive slots for concurrent progress.
- **Runner and server disagree.** Match rendered input, expert count, acceptance rule, penalties, and token limit. Then find the first differing output token. [Comparison procedure](performance.md#establish-a-baseline)

## What to include in a report

- **Environment** — revision, device, backend, model filename, and quantization.
- **Reproduction** — exact launch command, request body, and earliest relevant error.
- **Speed regression** — first-token latency, output length, and decode tokens/s.

[Server checks](../tools/server/server-context.cpp) · [Runner diagnostics](../examples/speculative-self/speculative-self.cpp)
