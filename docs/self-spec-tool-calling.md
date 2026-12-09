# Automatic tool calling with self speculation

With `llama-server --spec-type self`, automatic non-strict tool requests use
unconstrained generation. The chat template still includes tool descriptions,
parameter schemas and formatting instructions. The chat parser extracts
model-generated calls into `tool_calls`, and tool results are included in the
next turn's prompt. Automatic tool grammar and its lazy triggers are omitted.
No environment variable is needed.

This matches the common SGLang Qwen-parser path for `tool_choice: "auto"` with
`strict: false` (or omitted). It does not promise identical tokens or throughput
across the engines, nor guaranteed JSON/schema validity. This change leaves
Clover draft/verify, thresholds, exact verification and penalties unchanged.

The policy is limited to self speculation. Ordinary AR serving retains its
existing grammar behavior. Requests with `strict: true`, required/named tool
choice, explicit grammar or JSON response constraints retain their constraints;
self speculation rejects a resulting grammar with a specific error. Use AR for
constrained decoding. An unconstrained automatic call does not guarantee that
the model will choose a tool or produce valid arguments.

Example request fields:

```json
{
  "temperature": 0,
  "tool_choice": "auto",
  "tools": [{
    "type": "function",
    "function": {
      "name": "lookup_marker",
      "description": "Look up the marker for a key",
      "strict": false,
      "parameters": {
        "type": "object",
        "properties": {"key": {"type": "string"}},
        "required": ["key"]
      }
    }
  }]
}
```

## Validation

Build with `LLAMA_BUILD_TESTS=ON`, then run:

```sh
cmake --build build-cpu --target llama-server test-server-auto-tools
ctest --test-dir build-cpu -R '^test-server-auto-tools$' --output-on-failure
build-cpu/bin/test-server-auto-tools /path/to/Clover/chat_template.jinja
```
