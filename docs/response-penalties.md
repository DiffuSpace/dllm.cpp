# Control repetition and response length

Self mode applies penalties to both draft and verifier scores at temperature zero. Use `max_tokens` for a hard output limit.

## Penalize tokens the model has already emitted

| Request field | Default | Effect on a previously emitted token |
| --- | --- | --- |
| `presence_penalty` | `0` | Subtract the penalty once. |
| `frequency_penalty` | `0` | Subtract the penalty multiplied by the token’s response count. |
| `repeat_penalty` (alias `repetition_penalty`) | `1` | After subtraction, divide positive scores or multiply nonpositive scores by this factor. Values above one discourage repetition. |

**Example.** The prompt contains “blue” three times. The answer emits its first “blue” token. Its response count is **one**.

- The first token after prefill starts with empty response history.
- Every row in the next draft and verify pass uses the same committed counts.
- Rejected proposals never increment counts. Self mode uses the full response history regardless of `repeat_last_n`. [Penalty calculation](../common/speculative-penalty.cpp)

## Encourage a long answer to finish

Each bias grows linearly after its start position, then holds at its maximum. Positions count generated tokens only. These are Clover self-mode defaults.

| Target | Start position | Ramp length | Maximum bias |
| --- | ---: | ---: | ---: |
| Close a reasoning block with `</think>` | 4,096 | 4,096 tokens | 10 |
| Emit an end-of-generation token | 8,192 | 8,192 tokens | 10 |

- **Length.** At position 12,288, the default ramp adds 5 to each end-of-generation score. Another token can still win.
- **Think-end.** Only the first eligible row per block receives the bias. It stops after a committed `</think>` and is skipped for chats with thinking disabled.
- **Other architectures.** Both maximum biases default to zero. [Defaults and ramps](../common/speculative-penalty.cpp) · [Chat handling](../tools/server/server-context.cpp)

## Set a request policy

This [self-mode](server.md#start-a-server) request discourages repeats and disables both length adjustments.

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"clover","messages":[{"role":"user","content":"Describe the water cycle."}],
         "temperature":0,"max_tokens":256,"repeat_penalty":1.05,"presence_penalty":0.2,
         "speculative_penalties":{"think_end_bias":0,"length_bias":0}}'
```

- **SDK fields.** Send `presence_penalty` and `frequency_penalty` normally. Put `repeat_penalty` and `speculative_penalties` in `extra_body` with the OpenAI Python client.
- **Server defaults.** The `--spec-self-think-end-*` and `--spec-self-length-*` flags take `bias`, `start`, or `window`. Explicit request values override defaults. [CLI flags](../common/arg.cpp)
- **Valid settings.** Bias must be finite and nonnegative, start at least zero, and window at least one. A nonzero think-end bias requires a single `</think>` token. [Request parser](../tools/server/server-task.cpp)
- **Performance.** Width-16 entropy decoding can apply penalties during CUDA or Metal token selection. The host handles unsupported cases. Record the policy when benchmarking. [Selection path](../common/speculative-self.cpp)
