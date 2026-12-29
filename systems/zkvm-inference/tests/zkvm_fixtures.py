"""Shared fixtures: the zkvm-inference entrypoint loaded in process, /io and /models on tmp dirs.

Test modules wrap these in their own fixtures: a conftest.py here would shadow
harness/tests/conftest.py, which tests import as `conftest`."""

import importlib.machinery
import importlib.util
import json
import shutil
import stat
import struct
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from iproofs.schema import SchemaRegistry

HERE = Path(__file__).resolve().parent
SYSTEM = HERE.parent
ROOT = SYSTEM.parents[1]
REGISTRY = SchemaRegistry.from_tree(ROOT / "schema")
RUN_ID = "2026-12-28-zkvm-inference-l1-gpt2-p512-o512-prover-h200-hosted-1"
SHAPE = {"prompt_tokens": 512, "output_tokens": 512, "batch_size": 1, "batches_per_session": 5,
         "context_window": 1024}  # fmt: skip
PROMPTS = [[(i * 1013 + k * 37) % 50257 for k in range(512)] for i in range(5)]
MODEL_FILES = ("model.safetensors", "config.json", "generation_config.json", "merges.txt",
               "tokenizer.json", "tokenizer_config.json", "vocab.json")  # fmt: skip


def write_model(models: Path, seed: int = 0) -> None:
    """A tiny model: `h.0.mlp.c_proj.weight` as F32 [8, 4] in a safetensors file, its config, and
    stand-ins for the files the adapter does not read. Another seed is another model."""
    values = [((k * 37 + seed * 5) % 41 - 20) / 16 for k in range(32)]
    header = json.dumps({"h.0.mlp.c_proj.weight": {"dtype": "F32", "shape": [8, 4],
                                                  "data_offsets": [0, 128]}}).encode()  # fmt: skip
    for name in MODEL_FILES:
        (models / name).write_bytes(name.encode())
    (models / "config.json").write_text(json.dumps({"n_embd": 4, "n_inner": 8}))
    (models / "model.safetensors").write_bytes(
        len(header).to_bytes(8, "little") + header + struct.pack("<32f", *values)
    )


def load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    io, models = tmp_path / "io", tmp_path / "models"
    io.mkdir()
    models.mkdir()
    write_model(models)
    stub = HERE / "zkvm_stub.py"
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("IPROOFS_IO", str(io))
    monkeypatch.setenv("IPROOFS_MODELS", str(models))
    monkeypatch.setenv("IPROOFS_INPUTS", str(tmp_path / "inputs.json"))
    monkeypatch.setenv("IPROOFS_ZKVM_EXEC", str(stub))
    monkeypatch.delenv("IPROOFS_ZKVM_STUB", raising=False)
    loader = importlib.machinery.SourceFileLoader("zkvm_inference", str(SYSTEM / "entrypoint"))
    spec = importlib.util.spec_from_loader("zkvm_inference", loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def run_step(adapter: ModuleType, sub: str, **fields: Any) -> dict[str, Any]:
    """Write a schema-valid job.json, run one subcommand in process, return its schema-checked
    out.json."""
    io = adapter.host("/io")
    job = {"schema": "adapter-job/1", "contract": "adapter/1", "subcommand": sub, "run_id": RUN_ID,
           "workload": {"id": "l1-gpt2-p512-o512", "version": 1}, "control": False,
           "shape": SHAPE, **fields}  # fmt: skip
    assert REGISTRY.errors("adapter-job/1", job) == []
    (io / "job.json").write_text(json.dumps(job))
    adapter.sys.argv = ["entrypoint", sub, "/io/job.json", "/io/out.json"]
    assert adapter.main() == 0
    out: dict[str, Any] = json.loads((io / "out.json").read_text())
    assert REGISTRY.errors("adapter-out/1", out) == []
    return out


def commit(adapter: ModuleType, **over: Any) -> dict[str, Any]:
    return run_step(adapter, "commit", **{"model_dir": "/models", **over})


def prove(
    adapter: ModuleType, c: dict[str, Any], prompts: list[list[int]], **over: Any
) -> dict[str, Any]:
    adapter.host("/io/prompts.jsonl").write_text("".join(json.dumps(p) + "\n" for p in prompts))
    return run_step(adapter, "prove", commitment_id=c["commitment_id"], model_dir="/models",
                    prover_files=c["prover_files"], prompts_file="/io/prompts.jsonl",
                    batch_size=1, batches=len(prompts), **over)  # fmt: skip


def session(adapter: ModuleType, prompts: list[list[int]] = PROMPTS) -> dict[str, Any]:
    c = commit(adapter)
    return {"commit": c, "prove": prove(adapter, c, prompts)}


def recorded(adapter: ModuleType, c: dict[str, Any], to: str = "/io/verifier") -> list[str]:
    """What the harness does between jobs: the commitment's verifier files copied to a folder of
    their own, the only ones a verify gets."""
    folder = adapter.host(to)
    folder.mkdir(exist_ok=True)
    for f in c["verifier_files"]:
        shutil.copyfile(adapter.host(f), folder / Path(f).name)
    return [f"{to}/{Path(f).name}" for f in c["verifier_files"]]


def log(adapter: ModuleType) -> list[dict[str, Any]]:
    path = adapter.host("/io/commands.jsonl")
    return [json.loads(ln) for ln in path.read_text().splitlines()] if path.is_file() else []


def calls(adapter: ModuleType, word: str) -> list[list[str]]:
    """The logged command lines whose program is `word` or that hold it as an argument."""
    return [c["argv"] for c in log(adapter)
            if Path(c["argv"][0]).name == word or word in c["argv"]]  # fmt: skip
