# zkvm-inference

Adapter for [`darshankabariya/zkvm-inference`](https://github.com/darshankabariya/zkvm-inference) pinned at commit `cc176ff8f9d024508f1849c0fd0a8cddcad2a100`. Below, `U/` stands for `https://github.com/darshankabariya/zkvm-inference/blob/cc176ff8f9d024508f1849c0fd0a8cddcad2a100/`. Upstream describes itself as research code and makes no security claim beyond a conjectured bound ([U/SECURITY.md](https://github.com/darshankabariya/zkvm-inference/blob/cc176ff8f9d024508f1849c0fd0a8cddcad2a100/SECURITY.md)); what a proof states is in [`claim.yaml`](claim.yaml).

The row runs upstream's current design, build B: its own prover proves the model's arithmetic on a GPU, a program inside SP1 verifies that proof, and SP1 proves that run. The user gets one SP1 proof of about 1.3 MB a request.

## 1. Subcommands and the arguments passed

| Subcommand | What runs | Source |
|---|---|---|
| `info`, `setup` | No upstream command | |
| `commit` | `python -I -m intgpt2.convert --model /models/model.safetensors --config /models/config.json --calibration <upstream's> --out /io/state/prover/gpt2-int.bin --report ...`, then `tensor model-root /io/state/prover/gpt2-int.bin` | U/scripts/m1-setup.sh; U/INTEGRATION.md, "Once per model" |
| `prove` | `tensor model-request <weights> <prompts> req-<i> 512 512`, one process a reply and as many at a time as there are cores; then one `tensor card-session <weights> 28 <folder> cuda <request files>` for them all | U/INTEGRATION.md, "Writing the replies", "A session of requests" |
| `verify` | `tensor-model-verify --proof <proof> --request <file> --root <R>` | U/INTEGRATION.md, "Verify" |
| `perturb` | The converter twice, on W and on W′ made by `weight_change.py` | STANDARD.md §6.2 |

`mutate_reply` is not needed: the verifier takes the reply as an input. `verifier_setup` is not needed: the verifier documents no work before a proof. `DESCRIPTION` is set to upstream's GPT-2 description for every `tensor` command.

`prove` marks generation with `/io/marks`, and reports the session's one-time loading as the phase `session_setup` (`fixed_phases`). A proof is released when upstream reports it and only once its claim's bytes are the committed `R`, the request's prompt and its reply.

## 2. Verdict mapping

`verify` writes the request file from the harness's prompt and claimed reply, and takes `R` from the recorded `commit.json`, never from the proof's folder.

| Upstream outcome | Verdict |
|---|---|
| Exit 0, last line `VERIFIED` | `accept` |
| Exit 1, verdict line `REFUSED <word>: ...`, a word of U/crates/tensor-model-verifier/src/lib.rs `Refusal::word` other than `file` | `reject` |
| Exit 1, `REFUSED file: ...`: the bytes are no proof file | `invalid_call` |
| Exit 2, the file it cannot read is the proof | `invalid_call` |
| Exit 101, a panic | `no_verdict` |
| Anything else, exit 0 without `VERIFIED` included | the adapter exits non-zero |

The verdict line is the first that is `VERIFIED` or begins with `REFUSED `, since a refusal can quote an SP1 error of several lines; `accept` also needs `VERIFIED` to be the last line.

## 3. commitment_id, verifier_files, prover_files

- `verifier_files`: `commit.json`, 545 bytes: `R`, the SHA-256 of the integer weights file, the model files' digests and the pin.
- `commitment_id`: SHA-256 over the verifier files' names and digests, as the other adapters make it.
- `prover_files`: the integer weights file (128 MB), `R`'s saved tree (1.07 GB) and `made-from.json`, by which `prove` checks that `/models` is what `commit` read. In a P1 control it is not, and W′ is converted and proved as it is.

## 4. Values for system.yaml

One proof directory a request, one part, `proof.sp1`, covering the prompt and the reply. Proofs are released one at a time. `deterministic_proofs` is false because nothing here or upstream shows otherwise. `forbidden_flags` is empty: no option of the commands above weakens the statement.

## 5. Toolchain

Rust 1.99.0, protoc 29.4 and SP1 6.10.0's GPU server are upstream's own pins; the base is CUDA 12.8.1, with which that server was built. The converter's NumPy and safetensors are the wheels of upstream's `uv.lock` for Python 3.12.

**The guest program is upstream's tracked file, not a rebuild.** On 2026-12-28 a rebuild with `sp1up`'s toolchain gave a program 16 bytes longer with another key, whose proofs the verifier would refuse. The build therefore copies `programs/tensor-model-guest` and stops unless `tensor model-program` prints the recorded key.

## 6. CPU and GPU binding

Upstream's recorded runs use 15 CPUs and one card, which `prover-h200-hosted` gives. SP1 starts its GPU server on GPU 0 whatever is bound, so `prove` refuses a job bound to another. `TMPDIR` is a folder under `/io/work` for the session, since SP1 runs a program it writes there. `model-request` uses as many processes as the CPUs it is bound to.

## 7. Deviations from upstream's own set-up

- `-C target-cpu=x86-64-v3` where upstream's script builds with `native`, since the image is built elsewhere.
- Five requests a session, as the rung asks.

## 8. Plan

[`plan.yaml`](plan.yaml) names the source of every figure and check. It has no job yet.

## Open items

1. **No counted session.** The images workflow built the image on 2026-12-29 (UTC) from commit `732e4bf5`, with the network cut for the `RUN --network=none` steps; `system.yaml` pins its digest. One development session of slot 1 ran on it that day, hosted on a rented H200 as the image's own user: 5 of 5 proofs accepted by `iproofs reverify`, 18 of 18 tamper trials refused. Under Docker's own limits (no network, read-only root filesystem) nothing has run yet. `base`, `identity` and the plan's jobs follow the counted sessions.
2. The converter uses floating point. `commit` warns if the integer file is not the one upstream records.
3. The claim card has not been reviewed by the publisher.

4. SP1's step took 43 to 47 s a reply on that machine and 24 to 26 s on another H200 machine the day before. The cause is not known; upstream's record has 27 to 29 s.
5. An x86-64-v4 build (AVX-512) would pack SP1's field 16 to a vector where this one packs 8. Not built, not measured.

## Tests

`uv run pytest systems/zkvm-inference/tests`, on any laptop. The programs are [`tests/zkvm_stub.py`](tests/zkvm_stub.py), held to the real programs' output in [`tests/fixtures/`](tests/fixtures/README.md).
