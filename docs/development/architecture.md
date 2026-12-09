# Trace a chat request through dllm.cpp

Start in [tools/server/main.cpp](../../tools/server/main.cpp). It registers the routes, loads the model, and starts inference. The server target compiles `main.cpp` and `server-http.cpp`; the older `server.cpp` has a separate entry point. [Build target](../../tools/server/CMakeLists.txt)

## From messages to committed tokens

```mermaid
flowchart TD
    A["POST /v1/chat/completions"] --> B["Apply chat template and tokenize"]
    B --> C["Queue request for an available slot"]
    C --> D["Prefill prompt and sample first token"]
    D --> E{"Decode mode"}
    E -->|Autoregressive| F["Batch active slots for the next token"]
    E -->|Self| G["Draft a block and verify its prefix"]
    F --> H["Apply stopping rules and deliver output"]
    G --> H
```

1. **Format.** `oaicompat_chat_params_parse()` renders the template and records whether thinking is enabled. Inspect the result with `/apply-template`. [Chat parser](../../tools/server/server-common.cpp)
2. **Queue.** `handle_completions_impl()` tokenizes the prompt and creates a task. A task waits until a slot can own its sequence. [Route handlers](../../tools/server/server-context.cpp) · [Queue](../../tools/server/server-queue.h)
3. **Decode.** The model builds the graph. The context supplies positions and sequence state, schedules the graph, and returns scores. Self mode uses one slot and sequence zero. [Clover graph](../../src/models/clover-moe.cpp) · [Runtime context](../../src/llama-context.cpp)
4. **Emit.** `common_self_spec_step()` returns the accepted prefix and one pending token. The server checks stopping conditions token by token, then serializes a message or streaming chunk. [Round contract](../../common/speculative-self.h) · [Serializer](../../tools/server/server-task.cpp)

## Pick the owner of a change

| Change | Behavior to preserve | Start here |
| --- | --- | --- |
| Checkpoint format | Tensor names, shapes, mask token, and attention layout agree across export and load. | [Exporter](../../conversion/clover.py) · [Loader](../../src/models/clover-moe.cpp) |
| Acceptance | The first rejection ends the prefix. The next round sees only committed inputs. | [Shared round](../../common/speculative-self.cpp) |
| Response penalty | Count each committed output token once. CPU and device selection use the same history. | [Penalty logic](../../common/speculative-penalty.cpp) · [Request parser](../../tools/server/server-task.cpp) |
| HTTP option | Apply it at the correct boundary: server startup or individual request. Check streaming and final responses. | [Routes](../../tools/server/main.cpp) · [CLI parser](../../common/arg.cpp) |
| Backend optimization | Compare token IDs, accepted lengths, and timing on fixed input. | [CUDA](../../ggml/src/ggml-cuda/) · [Metal](../../ggml/src/ggml-metal/) |

**Isolate a difference**

- If the standalone runner also diverges, check tokenized inputs, the shared round, and the backend. [Runner](../../examples/speculative-self/speculative-self.cpp)
- If only HTTP diverges, compare the rendered prompt, effective request settings, and stopping rules. [Test selection](testing.md)
