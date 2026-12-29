# Real outputs of the prover at the pin

From one run of this adapter on one rented NVIDIA H200 on 2026-12-28, with the programs of
`cc176ff8f9d024508f1849c0fd0a8cddcad2a100` built on that machine (no image existed yet) and the
guest program file the repository tracks (`programs/tensor-model-guest`). The model is
`openai-community/gpt2` at `607a30d7`; five requests of 512 + 512 tokens. Not a counted session.

`verifier/<case>.{out,err,exit}`: `tensor-model-verify --proof P --request Q --root R`, on the CPU
with no GPU visible and no `/models`.

| Case | What was changed |
|---|---|
| `honest` | nothing |
| `reply-changed`, `prompt-changed` | token 0 of the claimed reply, of the prompt, plus one |
| `weights-changed` | the honest proof against the R of W' |
| `proved-on-other-weights` | a proof made with W' against the R of W |
| `bit-flipped` | one bit, a tenth of the way into the proof file |
| `truncated`, `missing` | the first half of the proof file; no file |

`prover/`: `model-root.out` whole; `card-session.out`, its session lines; `model-request.out`
without its two lines of token ids.
