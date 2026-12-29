"""info, setup, commit and prove on CPU: what is recorded as the commitment, five proofs of 512
tokens a session in the order asked, and nothing released that is not the run asked for."""

from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import zkvm_stub as stub
from zkvm_fixtures import (
    PROMPTS,
    calls,
    commit,
    load,
    log,
    prove,
    recorded,
    run_step,
    session,
    write_model,
)

COMMIT = "cc176ff8f9d024508f1849c0fd0a8cddcad2a100"


@pytest.fixture
def adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    return load(tmp_path, monkeypatch)


def released(adapter: ModuleType) -> list[str]:
    folder = adapter.host("/io/proofs")
    return sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []


def test_info_and_setup(adapter: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IPROOFS_ADAPTER_COMMIT", "a" * 40)
    monkeypatch.setenv("IPROOFS_ADAPTER_DIRTY", "false")
    out = run_step(adapter, "info")
    assert (out["system"], out["upstream_commit"]) == ("zkvm-inference", COMMIT)
    assert out["workloads"] == ["l1-gpt2-p512-o512"]
    assert out["optional_subcommands"] == ["perturb"]
    assert (out["adapter_commit"], out["adapter_dirty"]) == ("a" * 40, False)
    assert run_step(adapter, "setup")["ready"] is True


# ------------------------------------------------------------------ commit


def test_commit_records_the_root_upstream_printed(adapter: ModuleType) -> None:
    out = commit(adapter)
    weights = calls(adapter, "model-root")[-1][-1]
    root = stub.root_of(adapter.host(weights).read_bytes())
    assert any(root in adapter.host(f).read_text() for f in out["verifier_files"])
    assert set(out["verifier_files"]).isdisjoint(out["prover_files"])


def test_the_weights_never_reach_the_verifier(adapter: ModuleType) -> None:
    out = commit(adapter)
    weights = adapter.host(calls(adapter, "model-root")[-1][-1]).read_bytes()
    for f in out["verifier_files"]:
        assert adapter.host(f).read_bytes() != weights
        assert adapter.host(f).stat().st_size < 65536


def test_the_commitment_is_the_weights(adapter: ModuleType) -> None:
    """The same weights give the same commitment; other weights give another."""
    first = commit(adapter)["commitment_id"]
    assert commit(adapter)["commitment_id"] == first
    write_model(adapter.host("/models"), seed=1)
    assert commit(adapter)["commitment_id"] != first


def test_a_failed_command_stops_commit(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    broken = tmp_path / "broken"
    broken.write_text("#!/bin/sh\necho 'tensor: no such weights' >&2\nexit 1\n")
    broken.chmod(0o755)
    monkeypatch.setattr(adapter, "STUB", str(broken))
    with pytest.raises(SystemExit, match="no such weights"):
        commit(adapter)


# ------------------------------------------------------------------ prove


def test_five_prompts_give_five_proofs_in_order(adapter: ModuleType) -> None:
    out = session(adapter)["prove"]
    assert [p["request_index"] for p in out["proofs"]] == [0, 1, 2, 3, 4]
    assert released(adapter) == sorted(p["proof_id"] for p in out["proofs"])
    for prompt, p in zip(PROMPTS, out["proofs"], strict=True):
        assert p["claimed_output"] == stub.reply_of(prompt, 512)
        folder = adapter.host("/io/proofs") / p["proof_id"]
        assert sorted(f.name for f in folder.iterdir()) == sorted(p["parts"])


def test_each_released_proof_verifies_for_its_own_request(adapter: ModuleType) -> None:
    s = session(adapter)
    files = recorded(adapter, s["commit"])
    for prompt, p in zip(PROMPTS, s["prove"]["proofs"], strict=True):
        out = run_step(adapter, "verify", commitment_id=s["commit"]["commitment_id"],
                       verifier_files=files, request=prompt, claimed_output=p["claimed_output"],
                       proof_dir=f"/io/proofs/{p['proof_id']}")  # fmt: skip
        assert out["verdict"] == "accept"


def test_one_session_proves_every_request(adapter: ModuleType) -> None:
    """INTEGRATION.md: one model-request a reply, then one card-session for them all."""
    session(adapter)
    assert len(calls(adapter, "model-request")) == 5
    sessions = calls(adapter, "card-session")
    assert len(sessions) == 1
    at = sessions[0].index("card-session")
    assert sessions[0][at + 2] == "28"  # the piece of upstream's recorded H200 run
    assert sessions[0][at + 4] == "cuda"
    assert len(sessions[0][at + 5 :]) == 5


def test_every_reply_is_written_before_the_proofs(adapter: ModuleType) -> None:
    """§4.3: the generation marks bracket the replies, and proving starts after them."""
    out = session(adapter)["prove"]
    marks = [adapter.host(f"/io/marks/generation.{end}") for end in ("start", "end")]
    started = {w: [c["started_mono_ns"] for c in log(adapter) if w in c["argv"]]
               for w in ("model-request", "card-session")}  # fmt: skip
    assert max(started["model-request"]) < min(started["card-session"])
    assert all(m.is_file() for m in marks) or any("gen" in p["name"] for p in out["phases"])


@pytest.mark.parametrize("knob", ["swap", "drop", "fail", "other-root"])
def test_nothing_wrong_is_released(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch, knob: str
) -> None:
    """A proof of another reply, a missing one, a session that stops, and one run on another R."""
    c = commit(adapter)
    monkeypatch.setenv("IPROOFS_ZKVM_STUB", knob)
    with pytest.raises(SystemExit):
        prove(adapter, c, PROMPTS)
    wrong = {"swap": 0, "drop": 4, "fail": 1, "other-root": 0}[knob]
    assert f"req-{wrong}" not in released(adapter)


def test_a_prompt_of_another_length_is_refused_before_any_call(adapter: ModuleType) -> None:
    c = commit(adapter)
    before = len(log(adapter))
    with pytest.raises(SystemExit):
        prove(adapter, c, [PROMPTS[0][:-1]])
    assert len(log(adapter)) == before
    assert released(adapter) == []


def test_prove_refuses_another_commitments_files(adapter: ModuleType) -> None:
    c = commit(adapter)
    with pytest.raises(SystemExit):
        prove(adapter, {**c, "prover_files": ["/io/state/other.bin"]}, PROMPTS[:1])


def test_a_gpu_sp1_would_not_use_is_refused_before_any_call(
    adapter: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SP1 always proves on GPU 0: another bound card would sit idle while it is measured."""
    c = commit(adapter)
    before = len(log(adapter))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    with pytest.raises(SystemExit):
        prove(adapter, c, PROMPTS[:1])
    assert len(log(adapter)) == before
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert len(prove(adapter, c, PROMPTS[:1])["proofs"]) == 1


def test_sp1_gets_a_temporary_folder_under_io(adapter: ModuleType) -> None:
    """SP1 runs a program it writes there, which a container's /tmp may forbid."""
    session(adapter, PROMPTS[:1])
    (env,) = [c["env"] for c in log(adapter) if "card-session" in c["argv"]]
    assert env["TMPDIR"].startswith("/io/")
    assert adapter.host(env["TMPDIR"]).is_dir()


# ------------------------------------------------------------------ the command log (§4.3, §5.2)


def test_every_command_leaves_its_line_and_raw_output(adapter: ModuleType) -> None:
    s = session(adapter, PROMPTS[:2])
    run_step(adapter, "verify", commitment_id=s["commit"]["commitment_id"],
             verifier_files=recorded(adapter, s["commit"]), request=PROMPTS[0],
             claimed_output=s["prove"]["proofs"][0]["claimed_output"],
             proof_dir="/io/proofs/req-0")  # fmt: skip
    lines = log(adapter)
    raw = adapter.host("/io/raw")
    assert sorted(p.name for p in raw.iterdir()) == sorted(
        f"{line['raw']}.{end}" for line in lines for end in ("out", "err")
    )
    for k, line in enumerate(lines):
        sub, index, program = line["raw"].split("-", 2)
        assert (int(index), program) == (k, Path(line["argv"][0]).name)
        assert sub in ("commit", "prove", "verify")
        assert not any(str(adapter.host("/io")) in a for a in line["argv"])  # container paths
        assert "zkvm_stub.py" not in " ".join(line["argv"])


def test_the_command_lines_do_not_depend_on_the_prompt(adapter: ModuleType) -> None:
    """§11.1: once the marked arguments are left out, two sessions' lines are the same, so the
    prover identity is the prover's and not the request's."""

    def unmarked(lines: list[dict[str, Any]]) -> list[tuple[list[str], dict[str, str]]]:
        return [([a for i, a in enumerate(c["argv"]) if i not in c["request_args"]], c["env"])
                for c in lines]  # fmt: skip

    c = commit(adapter)
    start = len(log(adapter))
    prove(adapter, c, PROMPTS[:1])
    first = log(adapter)[start:]
    for path in adapter.host("/io/proofs").iterdir():
        path.rename(adapter.host("/io") / f"kept-{path.name}")
    prove(adapter, c, PROMPTS[1:2])
    second = log(adapter)[start + len(first) :]
    assert unmarked(first) == unmarked(second)
    assert all(c["request_args"] for c in first)
