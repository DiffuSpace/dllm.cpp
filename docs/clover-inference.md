# How Clover generates text

Clover uses the same model twice per round. It drafts several tokens together, then verifies them in one causal pass. Drafting pays off when enough proposals survive to justify the extra pass.

## Follow one round

Suppose the client has just seen `The`. That **pending token** is the next input the model must process. Use a four-token block and treat each word as one token.

1. **Draft.** Given `The [mask] [mask] [mask]`, Clover proposes `cat sat down`.
2. **Verify.** Clover scores all three proposals in one pass. Each score depends only on the words to its left.
3. **Accept the prefix.** Suppose `cat` and `sat` pass. At `down`, the verifier rejects the proposal and chooses `still`.
4. **Commit.** The round emits `cat sat still`. The cache ends at `sat`. The next round starts with `still` as its pending token.

The first rejection ends the accepted prefix. Scores farther right depend on the rejected word. Discarding that suffix lets the next round continue from the text the client saw. [Decoding loop](../common/speculative-self.cpp)

- **All proposals pass.** At width 16, the round returns up to 15 accepted proposals plus one verifier token.
- **Generation stops mid-block.** End-of-generation, a stop string, or the output budget can end the response early.

Related: [Server output handling](../tools/server/server-context.cpp)

## Choose the entry point

| Entry point | Concurrency | Token selection |
| --- | --- | --- |
| `llama-server -np 4` | Up to four active requests | Autoregressive sampling, one token per active request per step. |
| `llama-server --spec-type self` | One active request | Six verifier experts, entropy-based acceptance, temperature zero. |
| `llama-speculative-self` | One sequence | Defaults to the model’s normal expert count and greedy verification. Width zero runs autoregressively. |

The self-mode server can accept `sat` even if another token ranks first. Its probability threshold falls when the verifier spreads probability across more choices. This can change the answer at temperature zero. 

Related: [Server defaults](../common/common.h) · [Runner settings](../examples/speculative-self/README.md) · [Penalties](response-penalties.md)

## Why memory matters

- **Attention** lets each token consult earlier positions. **Recurrent layers** carry state that changes at each position. [Clover model](../src/models/clover-moe.cpp)
- **Before verification**, restore the prefix that drafting started from. **After verification**, retain only the processed inputs that survived.
- **The server** can roll back a rejected suffix. **The runner** defaults to restoring a checkpoint and replaying the inputs it kept. [Rollback and replay](../common/speculative-self.cpp)

Related: [GPU execution and caching](backend/execution.md) · [Request and source map](development/architecture.md)
