# Where a Clover round spends time

| What the engine retains | Work it saves |
| --- | --- |
| Expert weights | Reuses a routed expert across tokens or rounds without copying its weights again. |
| Sequence history | Continues from the committed prefix after a rejection. |
| Computation graphs and work buffers | Reuses a compatible schedule when switching back to draft or verify. |

## CUDA expert slot cache

With an [expert pack](../models.md#use-an-expert-pack) and a supported CUDA expert slot bank enabled via `--moe-slot-bank`, tokens routed to the same expert can share its resident weights. The slot bank is disabled by default.

1. The CUDA cache maps the layer’s expert ID to a device slot.
2. **Hit:** the indexed matrix multiplication reads the resident weights.
3. **Miss:** CUDA copies the expert’s projections from host memory before multiplying. Other tokens in the batch can reuse that fill. [CUDA implementation](../../ggml/src/ggml-cuda/ggml-cuda.cu)

More expert slots use more GPU memory and can reduce repeated copies.

## Apple Silicon and recurrent state

On a single Metal device, Clover can preview a block while reading the existing recurrent history.

1. **Preview** the masked block without overwriting recurrent history.
2. **Restore** the checkpoint when available. Reset the sequence position and trim attention entries added by the preview.
3. **Verify** from the original prefix. Verification writes state, so discard any rejected suffix. [Clover graph](../../src/models/clover-moe.cpp) · [Checkpoint implementation](../../src/llama-context.cpp)

## Token selection and graph reuse

- **Token selection.** The width-16 entropy path can return decisions from the GPU without copying all vocabulary scores. If the backend declines, the CPU selects. Check `gpu_draft` and `gpu_verify`. [Shared selector](../../common/speculative-self.cpp)
- **Phase switching.** Draft and verify use different attention masks. The runtime keeps each phase’s graph with its scheduler and checks compatibility before reuse. [Context scheduling](../../src/llama-context.cpp)

For a slowdown, compare accepted lengths first. If they match, inspect placement, transfers, and phase timings. If they differ, check the expert count, acceptance rule, and penalties. [Measurement procedure](../performance.md)
