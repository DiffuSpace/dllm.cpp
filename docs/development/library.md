# Use dllm.cpp from C++

- Link the `llama` CMake target for tokenization, context management, or a custom generation loop. [Public C API](../../include/llama.h)
- Use the [HTTP server](../server.md) for built-in chat templates, queueing, and self-speculation. The server and runner share the [block algorithm](../../common/speculative-self.h).

## Build a tokenizer client

This client tokenizes `Hello Clover` using a vocabulary fixture from the checkout. It requires no model weights.

**1. Save `main.cpp` in an empty client directory alongside the `dllm.cpp` checkout.**

```cpp
#include "llama-cpp.h"
#include <cstdio>

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "Usage: tokenizer MODEL.gguf\n");
        return 1;
    }
    auto params = llama_model_default_params();
    params.vocab_only = true;
    llama_model_ptr model(llama_model_load_from_file(argv[1], params));
    if (!model) {
        return 1;
    }

    const char text[] = "Hello Clover";
    llama_token ids[64];
    const int n = llama_tokenize(llama_model_get_vocab(model.get()), text,
                                 sizeof(text) - 1, ids, 64, false, false);
    if (n < 0) {
        std::fprintf(stderr, "Token buffer too small for this input\n");
        return 1;
    }
    for (int i = 0; i < n; ++i) {
        std::printf("%s%d", i ? " " : "", ids[i]);
    }
    std::puts("");
}
```

**2. Save `CMakeLists.txt` alongside it.**

```cmake
cmake_minimum_required(VERSION 3.16)
project(tokenizer_client LANGUAGES C CXX)
add_subdirectory("${DLLM_SOURCE}" dllm)
add_executable(tokenizer main.cpp)
target_link_libraries(tokenizer PRIVATE llama)
target_compile_features(tokenizer PRIVATE cxx_std_17)
```

**3. Set the checkout path and build from the client directory.**

```sh
DLLM_SOURCE=/absolute/path/to/dllm.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDLLM_SOURCE="$DLLM_SOURCE"
cmake --build build --parallel --target tokenizer
./build/tokenizer "$DLLM_SOURCE/models/ggml-vocab-llama-bpe.gguf"
```

- **Expected output:** `9906 95901` with the supplied llama-bpe fixture.
- The client treats input as plain text and disables automatic special tokens.
- For longer input, resize the buffer using the required length reported by `llama_tokenize`. [Tokenizer API](../../include/llama.h)

## Move from tokenization to generation

- A **model** owns weights and vocabulary. Keep it alive while its contexts exist.
- A **context** holds mutable inference state, including sequence history.
- A **sampler** selects a token from the model’s scores. [C++ ownership wrappers](../../include/llama-cpp.h)

| Stage | API | Action |
| --- | --- | --- |
| Initialize | `llama_backend_init`, `llama_model_load_from_file`, `llama_init_from_model` | Load full weights with `vocab_only = false`. Check model and context creation. |
| Prefill | `llama_tokenize`, `llama_batch_get_one`, `llama_decode` | Feed prompt batches. Check the decode result before reading scores. |
| Generate | `llama_sampler_init_greedy`, `llama_sampler_sample`, `llama_vocab_is_eog` | Sample the last row. Stop on end-of-generation or the output limit. Otherwise decode the sampled token. |
| Emit text | `llama_token_to_piece` | Append bytes. A token may contain only part of a UTF-8 character. |
| Release | `llama_sampler_free`, `llama_free`, `llama_model_free`, `llama_backend_free` | Release dependents before their owners. |

For a complete loop, follow `generate()` in the [standalone runner](../../examples/speculative-self/speculative-self.cpp).
