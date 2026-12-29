#!/usr/bin/env python3
"""A stand-in for zkvm-inference's programs at the pin, for CPU tests only.

The adapter runs `zkvm_stub.py <argv...>` when IPROOFS_ZKVM_EXEC names this file. Nothing here is a
captured upstream output: the commands, files and messages are read from the source at the pin
(crates/tensor-host/src/{main,model,card}.rs, crates/tensor-model-verifier/src/{main,lib}.rs,
convert/intgpt2/{convert,weights}.py).

- `... -m intgpt2.convert --model M --config C --calibration T --out F --report R` writes a small
  integer weights file in the layout of weights.py. Its `h0.mproj_w` is M's `h.0.mlp.c_proj.weight`
  quantized as convert.py's quantise_rows does; every other value is a constant.
- `tensor model-root W` prints `RESULT model_root R=... sha256=...` and saves `W.r`.
- `tensor model-request W TOKENS ID PROMPT NEW` prints a request file: the prompt and its reply.
- `tensor card-session W PIECE OUTDIR cuda|cpu REQUEST...` writes K.proof, K.claim (the bytes of
  crates/tensor/model/src/claim.rs) and K.sp1 per request and prints a line for each. It refuses a
  request made for another weights file.
- `tensor-model-verify --proof P --request Q --root R` makes upstream's comparisons in upstream's
  order (the root, the prompt, the reply) and ends with `VERIFIED` (0) or `REFUSED <word>: ...` (1);
  what it cannot start with exits 2.

Its "proof" is JSON sealed with a SHA-256, so a changed byte fails the stand-in of the
cryptographic check. That says nothing about the real one.

Knobs, IPROOFS_ZKVM_STUB=<name>. In the session: `swap` proves another reply than the request's,
`drop` leaves out the last request's proof, `fail` stops at the second request, `other-root` prints
another R. In verify: `panic` exits 101, `silent` exits 0 with no verdict, `refuse:<word>` refuses
with that word. Any other program exits 99.
"""

import hashlib
import json
import os
import struct
import sys
from itertools import batched
from pathlib import Path

KNOB = os.environ.get("IPROOFS_ZKVM_STUB", "")
# descriptions/gpt2-124m.txt's SHA-256, which the verifier has built in (lib.rs GPT2_DESCRIPTION)
DESCRIPTION = "0f71adab7929bf10a3f51a5effdf0f4f54e27629003f5946b3007a0203a0e426"
CONFIG = {"version": 1, "n_layer": 1, "n_head": 2, "n_embd": 4, "n_ctx": 1024, "vocab": 50257,
          "d_mlp": 8, "ln_eps": 1, "n_exp": 4, "n_gelu": 4}  # fmt: skip


class Refused(Exception):
    pass


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def arrays(c: dict[str, int]) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """weights.py's i32_layout and i8_layout: the names and lengths of the arrays, in file order."""
    d, f, h, v = c["n_embd"], c["d_mlp"], c["n_head"], c["vocab"]
    i32 = [("exp", c["n_exp"]), ("gelu", c["n_gelu"]), ("wpe", c["n_ctx"] * d)]
    i8 = []
    for n in range(c["n_layer"]):
        i32 += [(f"h{n}.{name}", size) for name, size in (
            ("ln1_g", d), ("ln1_b", d), ("attn_k", 1), ("attn_m", 3 * d), ("attn_b", 3 * d),
            ("score_m", h), ("score_k", h), ("proj_k", 1), ("proj_m", d), ("proj_b", d),
            ("ln2_g", d), ("ln2_b", d), ("fc_k", 1), ("fc_m", f), ("fc_b", f),
            ("mproj_k", 1), ("mproj_m", d), ("mproj_b", d))]  # fmt: skip
        i8 += [(f"h{n}.attn_w", 3 * d * d), (f"h{n}.proj_w", d * d), (f"h{n}.fc_w", f * d),
               (f"h{n}.mproj_w", d * f)]  # fmt: skip
    i32 += [("lnf_g", d), ("lnf_b", d), ("head_k", 1), ("head_m", v), ("emb_k", 1), ("emb_m", v),
            ("emb_c", d)]  # fmt: skip
    return i32, [*i8, ("head_w", v * d)]


TENSOR = "h.0.mlp.c_proj.weight"


def read_tensor(model: bytes) -> list[float]:
    """TENSOR's values from a safetensors file: a header length, a JSON header, the data."""
    size = int.from_bytes(model[:8], "little")
    start, end = json.loads(model[8 : 8 + size])[TENSOR]["data_offsets"]
    data = model[8 + size + start : 8 + size + end]
    return list(struct.unpack(f"<{len(data) // 4}f", data))


def quantised(values: list[float], f: int, d: int) -> bytes:
    """convert.py quantise_rows on the transpose of [f, d]: one row and one scale per output."""
    out: list[int] = []
    for row in range(d):
        channel = values[row::d]
        assert len(channel) == f
        scale = max(map(abs, channel)) / 127.0 or 1.0
        out += [max(-127, min(127, round(w / scale))) for w in channel]
    return struct.pack(f"<{len(out)}b", *out)


def weights_file(model: bytes) -> bytes:
    """A small integer weights file: the header, int32 arrays of ones, int8 matrices of fives but
    for h0.mproj_w, which is the model's."""
    i32, i8 = arrays(CONFIG)
    header = b"INTGPT2\x00" + struct.pack(f"<{len(CONFIG)}I", *CONFIG.values())
    ones = struct.pack("<i", 1) * sum(n for _, n in i32)
    changed = quantised(read_tensor(model), CONFIG["d_mlp"], CONFIG["n_embd"])
    small = b"".join(changed if name == "h0.mproj_w" else b"\x05" * n for name, n in i8)
    return header.ljust(64, b"\x00") + ones + small


def claim_bytes(root: str, prompt: list[int], reply: list[int]) -> bytes:
    """claim.rs `encode`: version 3, mode 2, R, the semantics identifier, one request."""
    name = b"intgpt2-v1"
    out = (3).to_bytes(4, "little") + (2).to_bytes(4, "little") + bytes.fromhex(root)
    out += len(name).to_bytes(4, "little") + name + (1).to_bytes(4, "little")
    for tokens in (prompt, reply):
        out += len(tokens).to_bytes(4, "little")
        out += b"".join(t.to_bytes(4, "little") for t in tokens)
    return out


def root_of(weights: bytes) -> str:
    return sha(b"R" + weights)


def reply_of(prompt: list[int], n: int) -> list[int]:
    seed = hashlib.sha256(json.dumps(prompt).encode()).digest()
    return [(seed[k % 32] * 191 + k * 7) % 50257 for k in range(n)]


def seal(claim: dict[str, object]) -> str:
    return sha(json.dumps(claim, sort_keys=True).encode())


def proof_file(root: str, prompt: list[int], reply: list[int]) -> bytes:
    claim: dict[str, object] = {"root": root, "prompt": prompt, "reply": reply}
    return json.dumps({"claim": claim, "seal": seal(claim)}).encode()


def request_text(commitment: str, prompt: list[int], reply: list[int]) -> str:
    ids = (" ".join(map(str, x)) for x in (prompt, reply))
    return "commitment {}\nsemantics intgpt2-v1\nprompt {}\nreply {}\n".format(commitment, *ids)


def read_request(path: str) -> dict[str, str]:
    """request.rs parse_request: each of four lines once, `#` lines skipped, ids by one space."""
    out: dict[str, str] = {}
    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name, _, rest = line.partition(" ")
        if name not in ("commitment", "semantics", "prompt", "reply") or name in out:
            raise ValueError(f"request file: {name}")
        out[name] = rest
    if len(out) != 4 or len(out["commitment"]) != 64:
        raise ValueError("request file: a line is missing")
    [int(w) for name in ("prompt", "reply") for w in out[name].split(" ")]
    return out


def ids(text: str) -> list[int]:
    return [int(w) for w in text.split(" ")]


def convert(args: list[str]) -> int:
    given = dict(batched(args, 2))
    assert set(given) == {"--model", "--config", "--calibration", "--out", "--report"}
    json.loads(Path(given["--config"]).read_text())
    data = weights_file(Path(given["--model"]).read_bytes())
    Path(given["--out"]).write_bytes(data)
    Path(given["--report"]).write_text(json.dumps({"bytes": len(data), "sha256": sha(data)}))
    print(f"wrote {given['--out']}: {len(data)} bytes, semantics intgpt2-v1, head matrix equalised")
    print(f"model commitment (SHA-256 of the file): {sha(data)}")
    return 0


def model_root(path: str) -> int:
    data = Path(path).read_bytes()
    Path(path + ".r").write_bytes(b"saved R " + root_of(data).encode())
    print(f"RESULT model_root R={root_of(data)} sha256={sha(data)} file_bytes={len(data)} log_n=4 "
          "columns=1 streamed=yes commit_s=0.001 peak_rss_MB=1.0 save_s=0.001 saved_bytes=72 "
          f"description_sha256={DESCRIPTION} sizes=1,2,4,1024,50257,8")  # fmt: skip
    return 0


def model_request(weights: str, tokens: str, name: str, prompt: str, new: str) -> int:
    lines = [ln.strip() for ln in Path(tokens).read_text().splitlines()]
    found = [ln[len(name) + 1 :] for ln in lines if ln.startswith(name + " ")]
    if not found:
        raise ValueError(f"{tokens}: no sequence {name}")
    p = ids(found[0])[: int(prompt)]
    print(f"# A request: the first {prompt} tokens of sequence {name} of {tokens} as the prompt,")
    print(request_text(sha(Path(weights).read_bytes()), p, reply_of(p, int(new))), end="")
    return 0


def card_session(weights: str, piece: str, outdir: str, backend: str, requests: list[str]) -> int:
    data = Path(weights).read_bytes()
    root = "e" * 64 if KNOB == "other-root" else root_of(data)
    saved = Path(weights + ".r")  # model-root's, read back when it is of these weights
    found = saved.is_file() and saved.read_bytes() == b"saved R " + root_of(data).encode()
    Path(outdir).mkdir(parents=True, exist_ok=True)
    print(f"RESULT card_sp1_client backend={backend} client_s=0.001")
    print(f"RESULT card_session_setup backend={backend} requests={len(requests)} piece={piece} "
          "table=card states_a_call=8 load_s=0.001 R_values_s=0.001 commit_R_s=0.001 "
          f"client_s=0.001 sp1_setup_s=0.001 setup_s=0.001 R_from={'saved' if found else 'made'} "
          f"R={root}")  # fmt: skip
    for k, path in enumerate(requests):
        if KNOB == "fail" and k == 1:
            raise ValueError(f"request {k} ({path}): the card is out of memory")
        q = read_request(path)
        if q["commitment"] != sha(data):
            raise ValueError(f"request {k} ({path}): the request's commitment {q['commitment']} is "
                             f"not the weights file's SHA-256 {sha(data)}")  # fmt: skip
        reply = ids(q["reply"])
        if KNOB == "swap":
            reply[0] += 1
        if KNOB == "drop" and k == len(requests) - 1:
            continue
        out = [f"{outdir}/{k}.{suffix}" for suffix in ("proof", "claim", "sp1")]
        prompt = ids(q["prompt"])
        made = (b"tensor proof", claim_bytes(root, prompt, reply), proof_file(root, prompt, reply))
        for name, content in zip(out, made, strict=True):
            Path(name).write_bytes(content)
        print(f"RESULT card_session_request index={k} request={path} tensor_s=0.001 sp1_s=0.001 "
              f"seconds=0.002 proof={out[0]} claim={out[1]} sp1_proof={out[2]}")  # fmt: skip
    print(f"RESULT card_session backend={backend} requests={len(requests)} setup_s=0.001 "
          "seconds=0.010")  # fmt: skip
    return 0


def check(data: bytes, q: dict[str, str], root: str) -> None:
    """lib.rs `open`, then `compare`: the first difference is the reason."""
    if KNOB.startswith("refuse:"):
        raise Refused(f"{KNOB.removeprefix('refuse:')}: asked for by the test")
    try:
        proof = json.loads(data)
        claim = proof["claim"]
    except (ValueError, KeyError) as e:
        raise Refused("file: not a proof file") from e
    if seal(claim) != proof["seal"]:
        raise Refused("proof: SP1's verifier rejects the proof")
    if claim["root"] != root:
        raise Refused("claim-root: the proof is about other weights")
    for name in ("prompt", "reply"):
        if claim[name] != ids(q[name]):
            raise Refused(f"claim-{name}: the {name} differs")


def model_verify(args: list[str]) -> int:
    given = dict(batched(args, 2))
    if set(given) != {"--proof", "--request", "--root"} or len(given["--root"]) != 64:
        raise ValueError("usage: tensor-model-verify --proof FILE --request FILE --root HEX")
    q = read_request(given["--request"])
    data = Path(given["--proof"]).read_bytes()
    print(f"proof file: {len(data)} bytes, sha256 {sha(data)}")
    if KNOB == "panic":
        print("a panic while verifying at src/lib.rs:1:1", file=sys.stderr)
        return 101
    if KNOB == "silent":
        return 0
    try:
        check(data, q, given["--root"])
    except Refused as e:
        print(f"REFUSED {e}")
        return 1
    print("check: SP1's verifier for compressed proofs accepts the proof")
    print("VERIFIED")
    return 0


def tensor(args: list[str]) -> int:
    code = 2
    match args:
        case ["model-root", w]:
            code = model_root(w)
        case ["model-request", w, tokens, name, prompt, new]:
            code = model_request(w, tokens, name, prompt, new)
        case ["card-session", w, piece, outdir, backend, *requests] if requests:
            code = card_session(w, piece, outdir, backend, requests)
        case _:
            print("usage: tensor ...", file=sys.stderr)
    return code


def main(argv: list[str]) -> int:
    program = Path(argv[0]).name if argv else ""
    if "intgpt2.convert" in argv:
        return convert(argv[argv.index("intgpt2.convert") + 1 :])
    calls = {"tensor": (tensor, 1), "tensor-model-verify": (model_verify, 2)}
    if program not in calls:
        return 99
    call, failed = calls[program]
    try:
        return call(argv[1:])
    except OSError as e:  # upstream: `<path>: <reason>`, and `tensor` puts its name before it
        said = f"{e.filename}: {e.strerror} (os error {e.errno})"
    except ValueError as e:
        said = str(e)
    print(f"tensor: {said}" if program == "tensor" else said, file=sys.stderr)
    return failed


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
