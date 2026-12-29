"""The adapter image on CPU: the Dockerfile rules, the pins and the paths the adapter calls, and the
files that name one another."""

import re
from pathlib import Path
from types import ModuleType

import pytest
import yaml
from zkvm_fixtures import ROOT, SYSTEM, load

from iproofs.provenance import dockerfile_problems

DOCKERFILE = (SYSTEM / "Dockerfile").read_text()
LOCK = (SYSTEM / "inputs.lock").read_text()


@pytest.fixture
def adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    return load(tmp_path, monkeypatch)


def test_dockerfile_rules() -> None:
    assert dockerfile_problems(DOCKERFILE, LOCK) == []


def test_every_locked_input_is_fetched() -> None:
    urls = [ln.split("\t")[1] for ln in LOCK.splitlines() if ln and ln[0] != "#"]
    assert len(urls) == len(set(urls)) == 9
    assert all(url in DOCKERFILE for url in urls)


def test_one_upstream_commit_everywhere(adapter: ModuleType) -> None:
    """INV-ADAPTER-2: the pin of the Dockerfile, the lock, the manifest, the cards and the adapter;
    B4: nothing edits upstream's source."""
    pin = adapter.UPSTREAM_COMMIT
    assert re.fullmatch(r"[0-9a-f]{40}", pin)
    assert f"zkvm-inference.git#{pin}" in DOCKERFILE
    assert f'test "$(git rev-parse HEAD)" = {pin}' in DOCKERFILE
    assert f"zkvm-inference.git#{pin}" in LOCK
    for name in ("system", "claim", "properties"):
        assert yaml.safe_load((SYSTEM / f"{name}.yaml").read_text())["upstream"]["commit"] == pin
    plan = yaml.safe_load((SYSTEM / "plan.yaml").read_text())
    assert plan["identity"]["upstream"]["commit"] == pin
    code = "\n".join(ln for ln in DOCKERFILE.splitlines() if not ln.startswith("#"))
    assert "patch" not in code
    assert "sed -i" not in code


def test_the_image_has_what_the_adapter_calls(adapter: ModuleType) -> None:
    assert f"{adapter.SRC}\n" in DOCKERFILE  # where upstream's checkout goes
    assert f"{adapter.SRC}/convert/.venv/bin/python" == adapter.PYTHON
    assert "python3 -m venv --without-pip convert/.venv" in DOCKERFILE
    for path in (adapter.TENSOR, adapter.VERIFIER):
        folder, name = path.rsplit("/", 1)
        assert re.search(rf"cp .*release/{name}\b.* {folder}/ ", DOCKERFILE.replace("\\\n", " "))
    assert "COPY zkvm-inference/entrypoint zkvm-inference/weight_change.py /opt/adapter/" in (
        DOCKERFILE
    )
    assert "strace" in DOCKERFILE  # STANDARD.md §6.4


def test_the_recorded_guest_program_is_the_one_proved() -> None:
    """A guest rebuilt elsewhere can differ by a few bytes, and the verifier then refuses each
    proof (`program`): the build takes upstream's tracked file and holds `tensor`
    to its recorded key."""
    assert "cp programs/tensor-model-guest crates/tensor-model-guest/" in DOCKERFILE
    assert "SP1_SKIP_PROGRAM_BUILD=true" in DOCKERFILE
    assert "tensor model-program | grep -q" in DOCKERFILE
    assert "vkey_bytes32" in DOCKERFILE


def test_the_gpu_server_is_where_the_adapters_user_looks() -> None:
    """SP1's client looks under $HOME and downloads what is missing; no subcommand may download."""
    home = re.search(r"useradd --uid 10001 .*--home-dir (\S+) ", DOCKERFILE)
    assert home is not None
    assert f"-C {home[1]}/.sp1/bin sp1-gpu-server" in DOCKERFILE
    assert DOCKERFILE.rstrip().endswith(
        'USER 10001\nENTRYPOINT ["python3", "/opt/adapter/entrypoint"]'
    )


def test_profile_is_a_gpu_prover(adapter: ModuleType) -> None:
    system = yaml.safe_load((SYSTEM / "system.yaml").read_text())
    assert system["profile"] == adapter.PROFILE == "prover-h200-hosted"
    assert system["workloads"] == adapter.WORKLOADS
    profile = yaml.safe_load((ROOT / "reference/v1.1.yaml").read_text())["profiles"][
        adapter.PROFILE
    ]
    assert (profile["kind"], profile["gpu"]["count"]) == ("prover", 1)


def test_the_level_asks_for_the_change_perturb_makes(adapter: ModuleType) -> None:
    level = yaml.safe_load((ROOT / "levels/L1.yaml").read_text())
    asked = level["systems"]["zkvm-inference"]["model_change"]
    assert adapter.adapter_module("weight_change").CHANGE in asked
