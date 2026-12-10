# Serve Clover over HTTP

One server process loads one model. Choose the decoding mode at startup. Both modes accept the same OpenAI-style chat request.

## Start a server

From the repository root, run one command with the Q4_0 GGUF from the [Quick Start](../README.md#2-get-a-clover-gguf). Adjust the model path if you chose a different quantization.

Related: [Build the binary](build.md) · [Prepare weights](models.md)

**One active chat.** Self mode drafts up to 15 tokens per round. Additional requests queue.

```sh
# One active request, width-16 self-speculative decoding
build/bin/llama-server -m models/Clover-35B-A3B-Preview-Q4_0.gguf --alias clover --spec-type self -np 1 -c 4096
```

**Concurrent chats.** Autoregressive mode batches active requests and supports nonzero temperature and grammars.

```sh
# Autoregressive decoding with four request slots
build/bin/llama-server -m models/Clover-35B-A3B-Preview-Q4_0.gguf --alias clover -np 4 -c 4096
```

Note:
- Check readiness from a second terminal with `curl -sS http://127.0.0.1:8080/health`. Wait for `{"status":"ok"}`.
- Read the client-facing model ID from `GET /v1/models`. The launch commands above use the alias `clover`.

## Send and stream a chat

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"clover","messages":[{"role":"user","content":"Give one example of a prime number."}],"temperature":0,"max_tokens":64}'
```

Note:
- **Read a reply.** The assistant turn is in `choices[0].message`. Its `finish_reason` is in `choices[0]`.
- **Set the budget.** `max_tokens` includes reasoning tokens. A short budget can expire before the final answer.
- **Stream a reply.** Add `"stream":true` and use `curl -N`. Read the `data:` events through `[DONE]`. [Streaming handler](../tools/server/server-context.cpp)
- **Use self mode.** Set temperature to zero. Repetition, frequency, and presence penalties are supported. Grammars, logit bias, and token-probability requests are rejected. [Response penalties](response-penalties.md)

## Routes exposed by this server

| Method and path | Result |
| --- | --- |
| `GET /health`, `/v1/health` | Model readiness. |
| `GET /models`, `/v1/models` | Model information and client-facing ID in `data`. |
| `GET /props` | Server configuration and default generation settings. |
| `POST /chat/completions`, `/v1/chat/completions` | Chat response from a `messages` array. |
| `POST /v1/completions` | OpenAI-style completion from a text `prompt`. |
| `POST /completion`, `/completions` | Native completion request and result format. |
| `POST /apply-template` | Rendered chat `prompt` without generation. |
| `POST /tokenize`, `/detokenize` | Convert between `content` and a `tokens` array. |

**Two clients give different answers?** Compare their `/apply-template` results first. Then send each rendered prompt to `/tokenize` with `"with_pieces":true` to inspect token boundaries.

Related: [Route registrations](../tools/server/main.cpp) · [Troubleshooting](troubleshooting.md)
