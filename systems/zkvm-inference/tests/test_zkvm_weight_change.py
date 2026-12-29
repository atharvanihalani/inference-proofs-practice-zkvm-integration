"""perturb and weight_change.py on CPU (STANDARD.md §6.2): W' differs from W by one stored weight
and one integer code, the same one every time, and the record says which."""

import json
import struct
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import zkvm_stub as stub
from zkvm_fixtures import calls, commit, load, run_step, write_model


@pytest.fixture
def adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    return load(tmp_path, monkeypatch)


@pytest.fixture
def change(adapter: ModuleType) -> ModuleType:
    module: ModuleType = adapter.adapter_module("weight_change")
    return module


def perturb(adapter: ModuleType, module: ModuleType, **over: Any) -> dict[str, Any]:
    out: dict[str, Any] = run_step(adapter, "perturb", **{
        "change": module.CHANGE, "model_dir": "/models", "out_dir": "/io/perturbed",
        **over})["perturbation"]  # fmt: skip
    return out


def test_one_stored_weight_and_one_code_move(adapter: ModuleType, change: ModuleType) -> None:
    record = perturb(adapter, change)
    w = adapter.host("/models/model.safetensors").read_bytes()
    w_prime = adapter.host("/io/perturbed/model.safetensors").read_bytes()
    before, after = stub.read_tensor(w), stub.read_tensor(w_prime)
    moved = [k for k, (a, b) in enumerate(zip(before, after, strict=True)) if a != b]
    assert moved == [record["index"]]
    assert abs(after[moved[0]]) < abs(before[moved[0]])
    assert w[: len(w) - 128] == w_prime[: len(w_prime) - 128]  # the header
    codes = [struct.unpack("<32b", stub.quantised(v, 8, 4)) for v in (before, after)]
    pairs = [(a, b) for a, b in zip(*codes, strict=True) if a != b]
    assert pairs == [(record["old"], record["new"])]
    assert abs(record["old"]) - abs(record["new"]) == 1


def test_every_other_file_is_copied_and_w_is_untouched(
    adapter: ModuleType, change: ModuleType
) -> None:
    models = adapter.host("/models")
    before = {p.name: p.read_bytes() for p in models.iterdir()}
    perturb(adapter, change)
    assert {p.name: p.read_bytes() for p in models.iterdir()} == before
    after = {p.name: p.read_bytes() for p in adapter.host("/io/perturbed").iterdir()}
    assert set(after) == set(before)
    assert [n for n in before if after[n] != before[n]] == ["model.safetensors"]


def test_the_change_is_the_same_every_time(adapter: ModuleType, change: ModuleType) -> None:
    first = perturb(adapter, change)
    second = perturb(adapter, change, out_dir="/io/again")
    assert first == second
    files = [adapter.host(f"/io/{d}/model.safetensors") for d in ("perturbed", "again")]
    assert files[0].read_bytes() == files[1].read_bytes()


def test_the_digests_are_the_integer_files(adapter: ModuleType, change: ModuleType) -> None:
    """The record names W and W' by the integer weights file, the thing R commits to."""
    record = perturb(adapter, change)
    for field, folder in (("digest_w", "/models"), ("digest_w_prime", "/io/perturbed")):
        model = adapter.host(f"{folder}/model.safetensors").read_bytes()
        assert record[field] == "sha256:" + stub.sha(stub.weights_file(model))
    assert record["digest_w"] != record["digest_w_prime"]


def test_w_prime_has_another_root(adapter: ModuleType, change: ModuleType) -> None:
    first = commit(adapter)["commitment_id"]
    perturb(adapter, change)
    w_prime = adapter.host("/io/perturbed/model.safetensors").read_bytes()
    adapter.host("/models/model.safetensors").write_bytes(w_prime)
    record = {"tensor": "t", "index": 0, "old": 1, "new": 0, "unit": "u", "digest_w": "sha256:a",
              "digest_w_prime": "sha256:b", "digest_tool": None}  # fmt: skip
    out = commit(adapter, control={"id": "C3", "perturbation": record})
    assert out["commitment_id"] != first


def test_the_weight_that_sets_the_scale_is_never_chosen(change: ModuleType) -> None:
    """By hand: one channel of 127, 64, -3, 0 has scale 1, so 64 moves to 63."""
    made = change.choose((127.0, 64.0, -3.0, 0.0), 4, 1, 0)
    assert (made.row, made.col, made.code_old, made.code_new) == (0, 1, 64, 63)
    assert (made.old, made.new, made.scale) == (64.0, 63.0, 1.0)


def test_a_negative_weight_moves_toward_zero(change: ModuleType) -> None:
    made = change.choose((127.0, -100.0, 5.0), 3, 1, 0)
    assert (made.code_old, made.code_new, made.new) == (-100, -99, -99.0)


def test_a_channel_with_nothing_to_move_is_passed_over(change: ModuleType) -> None:
    """Two channels, [f=2, d=2] stored row by row: the first is all zeros."""
    made = change.choose((0.0, 127.0, 0.0, 50.0), 2, 2, 1000)
    assert (made.row, made.col, made.at) == (1, 1, 1000 + 4 * 3)


def test_no_weight_that_can_move_is_refused(change: ModuleType) -> None:
    with pytest.raises(SystemExit):
        change.choose((0.0, 1.0, 0.0, 1.0), 2, 2, 0)


def test_another_change_than_the_levels_is_refused(adapter: ModuleType, change: ModuleType) -> None:
    with pytest.raises(SystemExit):
        perturb(adapter, change, change="every weight of block 3")
    assert calls(adapter, "intgpt2.convert") == []


def test_a_change_that_moves_more_than_one_code_is_refused(
    adapter: ModuleType, change: ModuleType, tmp_path: Path
) -> None:
    """The check on what the converter wrote: a second differing byte stops perturb."""
    models = adapter.host("/models")
    made = change.write(models, tmp_path / "out", change.CHANGE)
    w, w_prime = tmp_path / "w.bin", tmp_path / "w-prime.bin"
    w.write_bytes(stub.weights_file((models / "model.safetensors").read_bytes()))
    data = bytearray(stub.weights_file((tmp_path / "out/model.safetensors").read_bytes()))
    w_prime.write_bytes(data)
    assert change.record(made, w, w_prime)["old"] == made.code_old
    data[100] ^= 1
    w_prime.write_bytes(data)
    with pytest.raises(SystemExit):
        change.record(made, w, w_prime)


@pytest.mark.parametrize("damage", ["no tensor", "another shape"])
def test_another_model_is_refused(adapter: ModuleType, change: ModuleType, damage: str) -> None:
    models = adapter.host("/models")
    write_model(models)
    if damage == "no tensor":
        header = json.dumps({"other": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}})
        (models / "model.safetensors").write_bytes(
            len(header).to_bytes(8, "little") + header.encode() + bytes(4)
        )
    else:
        (models / "config.json").write_text(json.dumps({"n_embd": 8, "n_inner": 8}))
    with pytest.raises(SystemExit):
        perturb(adapter, change)
