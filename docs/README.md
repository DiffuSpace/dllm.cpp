# dllm.cpp documentation

- **First run?** [Build the server and send a chat request](../README.md#build-the-server).
- **First code change?** [Trace a request through the engine](development/architecture.md).

## Run Clover

- [Build](build.md) — compile the tools and check CPU, Metal, or CUDA device discovery.
- [Model weights](models.md) — convert a checkpoint, quantize it, or prepare an expert pack.
- [HTTP API](server.md) — serve a chat, stream tokens, and inspect the rendered prompt.
- [Response penalties](response-penalties.md) — control repetition and long reasoning traces.
- [Troubleshooting](troubleshooting.md) — diagnose startup failures, rejected requests, and unexpected output.

## Understand and measure the engine

- [One decoding round](clover-inference.md) — follow a proposal through verification and rollback.
- [Backend execution](backend/execution.md) — see what the GPU keeps between rounds.
- [Performance](performance.md) — measure acceptance, first-token latency, and decode throughput.
- [Runner example](../examples/speculative-self/README.md#compare-two-runs) — compare two runs on identical input.

## Develop against the fork

- [Architecture and source map](development/architecture.md) — find the code that owns a behavior.
- [C API from C++](development/library.md) — build a tokenizer client and follow the generation lifecycle.
- [Testing](development/testing.md) — choose a test for the change you made.
- [Repository instructions](../AGENTS.md) — review the contribution rules for people and coding agents.
