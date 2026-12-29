"""The MODEL check's weight change for zkvm-inference (STANDARD.md §6.2), on a CPU, standard
library only.

zkvm-inference does not commit the FP32 weights as stored: its converter quantizes them once, and
`R` commits to the integer weights file it writes (U is https://github.com/darshankabariya/
zkvm-inference/blob/cc176ff8f9d024508f1849c0fd0a8cddcad2a100). In that file a dense layer is an
int8 matrix with one row per output channel (U/convert/intgpt2/weights.py, layer_i8_fields). A
row's scale is its largest |w| / 127, and a weight's code is rint(w / scale), both in float64
(U/convert/intgpt2/convert.py, quantise_rows; GPT-2 stores the transpose, [in, out], so `convert`
passes `.T`).

The tensor changed here is `h.0.mlp.c_proj.weight`, block 0's MLP down projection, F32 [d_mlp,
n_embd], read at every token: `h0.mproj_w` in the integer file. W' moves one stored weight by one
scale step toward zero. The weight that sets its channel's scale is never chosen, so the scale and
every other code of the tensor stay as they were.

The converter also runs the float model on its calibration text to choose activation formats, so a
change could in principle move one of those. `record` therefore reads the two integer files
upstream's converter wrote from W and W', and refuses the change unless they differ in one byte:
the chosen code. The digests are upstream's model commitment `H`, the SHA-256 of the integer
weights file (U/convert/intgpt2/weights.py, commitment).
"""

import hashlib
import json
import math
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path

TENSOR = "h.0.mlp.c_proj.weight"
MODEL, CONFIG = "model.safetensors", "config.json"
# the words of levels/L1.yaml systems.zkvm-inference.model_change that say what changes
CHANGE = ("one int8 weight of a block-0 dense layer moved by one step toward zero in the integer "
          "weights file")  # fmt: skip
TOP = 127  # quantise_rows: the largest entry of a row maps to 127
INT_MAGIC, INT_HEADER = b"INTGPT2\x00", 64  # weights.py MAGIC, HEADER_BYTES
CHUNK = 1 << 24


@dataclass(frozen=True)
class Change:
    row: int  # of the integer matrix: the output channel
    col: int  # the input
    d: int  # n_embd, the matrix's rows
    f: int  # d_mlp, its columns
    old: float  # the stored weight, F32
    new: float
    code_old: int
    code_new: int
    scale: float
    at: int  # byte offset of the stored weight in model.safetensors


def f32(x: float) -> float:
    """x rounded to float32, ties to even."""
    return float(struct.unpack("<f", struct.pack("<f", x))[0])


def code(w: float, scale: float) -> int:
    """quantise_rows on one weight: rint (ties to even), clipped to +-127."""
    return max(-TOP, min(TOP, round(w / scale)))


def read_tensor(path: Path, f: int, d: int) -> tuple[int, tuple[float, ...]]:
    """(file offset of element 0, the values) of TENSOR, which must be F32 [f, d]: a safetensors
    file is an 8-byte little-endian header length, the JSON header, then the data."""
    with path.open("rb") as g:
        size = int.from_bytes(g.read(8), "little")
        info = json.loads(g.read(size)).get(TENSOR)
        if info is None:
            raise SystemExit(f"zkvm-inference: {path.name} holds no {TENSOR}")
        start, end = info["data_offsets"]
        if info["dtype"] != "F32" or info["shape"] != [f, d] or end - start != 4 * f * d:
            raise SystemExit(f"zkvm-inference: {TENSOR} is {info['dtype']} {info['shape']}, not "
                             f"F32 [{f}, {d}] (d_mlp, n_embd)")  # fmt: skip
        g.seek(8 + size + start)
        data = g.read(4 * f * d)
    return 8 + size + start, struct.unpack(f"<{f * d}f", data)


def dims(model_dir: Path) -> tuple[int, int]:
    """(d_mlp, n_embd); GPT-2's config leaves n_inner null or out for 4 n_embd."""
    config = json.loads((model_dir / CONFIG).read_text())
    d = config.get("n_embd")
    f = config.get("n_inner") or (4 * d if isinstance(d, int) else None)
    if not (isinstance(f, int) and isinstance(d, int) and f > 0 and d > 0):
        raise SystemExit(f"zkvm-inference: {CONFIG} gives n_inner {f!r}, n_embd {d!r}")
    return f, d


def choose(values: tuple[float, ...], f: int, d: int, offset: int) -> Change:
    """The first output channel with a weight that can move, and in it the weight with the largest
    code of those that do not set the scale (the lowest index on a tie)."""
    for row in range(d):
        channel = values[row::d]
        top = max(abs(w) for w in channel)
        if not (math.isfinite(top) and top > 0):
            continue
        scale = top / TOP
        codes = [code(w, scale) for w in channel]
        for col in sorted(range(f), key=lambda i: (-abs(codes[i]), i)):
            w, before = channel[col], codes[col]
            if before == 0:
                break  # the rest of the channel is zero too
            if abs(w) == top:
                continue
            sign = 1 if before > 0 else -1
            new = f32(w - sign * scale)
            if code(new, scale) == before - sign:
                at = offset + 4 * (col * d + row)
                return Change(row, col, d, f, w, new, before, before - sign, scale, at)
    raise SystemExit(f"zkvm-inference: no weight of {TENSOR} moves by one code")


def write(model_dir: Path, out_dir: Path, change: str) -> Change:
    """W' in out_dir: model_dir's files, names kept, with the one weight changed."""
    if CHANGE not in change:
        raise SystemExit(f"zkvm-inference: perturb makes the level's change ({CHANGE}), not "
                         f"{change!r}")  # fmt: skip
    f, d = dims(model_dir)
    offset, values = read_tensor(model_dir / MODEL, f, d)
    made = choose(values, f, d, offset)
    shutil.copytree(model_dir, out_dir, copy_function=shutil.copyfile, dirs_exist_ok=True)
    # copytree copies a directory's mode, and /models is read-only: the harness moves W' out of
    # /io/perturbed afterwards, which needs writable directories (runner.py _perturb)
    for q in [out_dir, *out_dir.rglob("*")]:
        q.chmod(0o755 if q.is_dir() else 0o644)
    with (out_dir / MODEL).open("r+b") as g:
        g.seek(made.at)
        g.write(struct.pack("<f", made.new))
    return made


def code_offset(path: Path, made: Change) -> int:
    """Where the integer weights file at `path` holds the changed code: weights.py i32_layout and
    i8_layout, from the file's own header."""
    with path.open("rb") as g:
        head = g.read(INT_HEADER)
    if len(head) < INT_HEADER or head[:8] != INT_MAGIC:
        raise SystemExit(f"zkvm-inference: {path.name} is not an integer GPT-2 weights file")
    _, layers, heads, d, ctx, vocab, f, _, n_exp, n_gelu = struct.unpack_from("<10I", head, 8)
    block = 14 * d + 2 * f + 2 * heads + 4  # layer_i32_fields
    n32 = n_exp + n_gelu + ctx * d + layers * block + 3 * d + 2 * vocab + 2
    attn, proj, fc, mproj = 3 * d * d, d * d, f * d, d * f  # layer_i8_fields
    n8 = layers * (attn + proj + fc + mproj) + vocab * d
    if (d, f) != (made.d, made.f) or path.stat().st_size != INT_HEADER + 4 * n32 + n8:
        raise SystemExit(f"zkvm-inference: {path.name} has not the layout of weights.py")
    return int(INT_HEADER + 4 * n32 + attn + proj + fc + made.row * f + made.col)


def differing(a: Path, b: Path, most: int = 8) -> list[tuple[int, int, int]]:
    """The first `most` (offset, byte of a, byte of b) at which two files of one size differ."""
    if a.stat().st_size != b.stat().st_size:
        raise SystemExit("zkvm-inference: the integer files of W and W' differ in size")
    out: list[tuple[int, int, int]] = []
    with a.open("rb") as g, b.open("rb") as h:
        pos = 0
        while (x := g.read(CHUNK)) and len(out) < most:
            y = h.read(CHUNK)
            if x != y:
                pairs = enumerate(zip(x, y, strict=True), start=pos)
                out += [(i, p, q) for i, (p, q) in pairs if p != q]
            pos += len(x)
    return out[:most]


def sha256(path: Path) -> str:
    with path.open("rb") as g:
        return "sha256:" + hashlib.file_digest(g, "sha256").hexdigest()


def record(made: Change, w_int: Path, w_prime_int: Path) -> dict[str, object]:
    """The perturbation record (§6.2), once the integer files the converter wrote from W and W'
    are seen to differ in the one code."""
    at = code_offset(w_int, made)
    want = [(at, made.code_old & 0xFF, made.code_new & 0xFF)]
    if (found := differing(w_int, w_prime_int)) != want:
        raise SystemExit(f"zkvm-inference: the integer files of W and W' differ at {found}, not "
                         f"only at {want}")  # fmt: skip
    tool = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return {
        "tensor": TENSOR,
        "index": made.col * made.d + made.row,
        "old": made.code_old,
        "new": made.code_new,
        "unit": f"one step of the int8 code toward zero: code {made.code_old} to {made.code_new} "
                f"at row {made.row}, column {made.col} of h0.mproj_w, byte {at} of the integer "
                f"weights file and the only one that differs, at the channel's scale "
                f"{made.scale!r}, unchanged. Made by moving the stored F32 weight {made.old!r} to "
                f"{made.new!r}, byte {made.at} of {MODEL}",
        "digest_w": sha256(w_int),
        "digest_w_prime": sha256(w_prime_int),
        "digest_tool": "upstream's model commitment H, the SHA-256 of the integer weights file "
                       "(convert/intgpt2/weights.py, commitment), computed by systems/"
                       f"zkvm-inference/weight_change.py (sha256:{tool})",
    }  # fmt: skip
