"""verify and its controls on CPU: the verdict of every documented outcome, the inputs the verifier
is given, and one change at a time to an accepted proof (STANDARD.md §6.1, §6.2). Every upstream
process is zkvm_stub.py, so these show that a change reaches the verifier, not that the real one
catches it."""

import json
import shutil
from itertools import batched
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
    prove,
    recorded,
    run_step,
    session,
    write_model,
)

REJECTED = ("program", "exit-code", "public-values", "proof", "claim-root", "claim-prompt",
            "claim-reply", "description")  # fmt: skip
PERTURBATION = {"tensor": "t", "index": 0, "old": "00", "new": "01", "unit": "u",
                "digest_w": "sha256:a", "digest_w_prime": "sha256:b",
                "digest_tool": None}  # fmt: skip


@pytest.fixture
def adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    return load(tmp_path, monkeypatch)


@pytest.fixture
def proved(adapter: ModuleType) -> dict[str, Any]:
    """The verify job of one accepted proof, as the harness writes it from its own record."""
    s = session(adapter, PROMPTS[:1])
    return {"commitment_id": s["commit"]["commitment_id"],
            "verifier_files": recorded(adapter, s["commit"]), "request": PROMPTS[0],
            "claimed_output": s["prove"]["proofs"][0]["claimed_output"],
            "proof_dir": "/io/proofs/req-0"}  # fmt: skip


def verify(adapter: ModuleType, job: dict[str, Any], **over: Any) -> dict[str, Any]:
    return run_step(adapter, "verify", **{**job, **over})


def proof_part(adapter: ModuleType, folder: str = "/io/proofs/req-0") -> Path:
    """The file the verifier is given as the proof: the one part the stub can open."""
    parts = [p for p in adapter.host(folder).iterdir() if p.read_bytes().startswith(b'{"claim"')]
    assert len(parts) == 1
    return parts[0]


def change_model(adapter: ModuleType) -> None:
    write_model(adapter.host("/models"), seed=1)


# ------------------------------------------------------------------ the inputs


def test_the_honest_proof_is_accepted_without_weights(
    adapter: ModuleType, proved: dict[str, Any]
) -> None:
    shutil.rmtree(adapter.host("/models"))  # verify has no /models and no prover state (§6.4)
    shutil.rmtree(adapter.host("/io/state"), ignore_errors=True)
    out = verify(adapter, proved)
    assert (out["verdict"], out["raw_exit_code"], out["raw_last_line"]) == ("accept", 0, "VERIFIED")
    argv = calls(adapter, "tensor-model-verify")[-1]
    assert not any("/models" in a or "/io/state" in a for a in argv)


def test_the_verifier_gets_the_harness_request_and_root(
    adapter: ModuleType, proved: dict[str, Any]
) -> None:
    """R comes from the recorded commitment, the tokens from the job: nothing from the proof."""
    claim = json.loads(proof_part(adapter).read_bytes())["claim"]
    verify(adapter, proved)
    argv = calls(adapter, "tensor-model-verify")[-1]
    given = dict(batched(argv[1:], 2))
    assert set(given) == {"--proof", "--request", "--root"}
    assert given["--root"] == claim["root"]
    q = stub.read_request(str(adapter.host(given["--request"])))
    assert stub.ids(q["prompt"]) == proved["request"]
    assert stub.ids(q["reply"]) == proved["claimed_output"]


def test_a_root_or_request_beside_the_proof_is_ignored(
    adapter: ModuleType, proved: dict[str, Any]
) -> None:
    """AGENTS.md rule 6. The prover proves other tokens on other weights and sends the matching
    request and commitment files with the proof; the recorded ones still decide."""
    prompt, reply = [1] * 512, [2] * 512
    folder = adapter.host("/io/proofs/req-0")
    proof_part(adapter).write_bytes(stub.proof_file("f" * 64, prompt, reply))
    for name in ("request.txt", "request-0.txt"):
        (folder / name).write_text(stub.request_text("0" * 64, prompt, reply))
    for f in proved["verifier_files"]:
        text = adapter.host(f).read_text()
        root = calls_root(adapter, proved)
        (folder / Path(f).name).write_text(text.replace(root, "f" * 64))
    assert verify(adapter, proved)["verdict"] == "reject"


def calls_root(adapter: ModuleType, job: dict[str, Any]) -> str:
    """The R the adapter reads from the recorded files, as its own verify call passes it."""
    verify(adapter, job)
    argv = calls(adapter, "tensor-model-verify")[-1]
    return str(argv[argv.index("--root") + 1])


def test_files_that_are_not_the_commitment_stop_verify(
    adapter: ModuleType, proved: dict[str, Any]
) -> None:
    before = len(calls(adapter, "tensor-model-verify"))
    with pytest.raises(SystemExit):
        verify(adapter, proved, commitment_id="sha256:" + "1" * 64)
    path = adapter.host(proved["verifier_files"][0])
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(SystemExit):
        verify(adapter, proved)
    assert len(calls(adapter, "tensor-model-verify")) == before


# ------------------------------------------------------------------ one change at a time


@pytest.mark.parametrize("at", [0, 255, 511])
def test_c1_a_changed_reply_token_is_rejected(
    adapter: ModuleType, proved: dict[str, Any], at: int
) -> None:
    reply = list(proved["claimed_output"])
    reply[at] = (reply[at] + 1) % 50257
    out = verify(adapter, proved, claimed_output=reply)
    assert (out["verdict"], out["raw_exit_code"]) == ("reject", 1)
    assert "claim-reply" in out["raw_last_line"]


@pytest.mark.parametrize("at", [0, 300, 511])
def test_c2_a_changed_prompt_token_is_rejected(
    adapter: ModuleType, proved: dict[str, Any], at: int
) -> None:
    request = list(proved["request"])
    request[at] = (request[at] + 1) % 50257
    out = verify(adapter, proved, request=request)
    assert (out["verdict"], out["raw_exit_code"]) == ("reject", 1)
    assert "claim-prompt" in out["raw_last_line"]


def test_c3_an_honest_proof_is_rejected_against_other_weights(
    adapter: ModuleType, proved: dict[str, Any]
) -> None:
    change_model(adapter)
    c3 = commit(adapter, control={"id": "C3", "perturbation": PERTURBATION})
    assert c3["commitment_id"] != proved["commitment_id"]
    out = verify(adapter, proved, commitment_id=c3["commitment_id"],
                 verifier_files=recorded(adapter, c3, "/io/verifier-w-prime"))  # fmt: skip
    assert (out["verdict"], out["raw_exit_code"]) == ("reject", 1)
    assert "claim-root" in out["raw_last_line"]


def test_p1_a_proof_made_with_other_weights_is_rejected(
    adapter: ModuleType, proved: dict[str, Any]
) -> None:
    """Commit W, prove with W' in a P1 control job: W's R refuses what comes out (§6.2)."""
    shutil.rmtree(adapter.host("/io/proofs"))
    c = commit(adapter)
    change_model(adapter)
    out = prove(adapter, c, PROMPTS[:1], control={"id": "P1", "perturbation": PERTURBATION})
    claimed = out["proofs"][0]["claimed_output"]
    out = verify(adapter, proved, claimed_output=claimed)
    assert (out["verdict"], out["raw_exit_code"]) == ("reject", 1)
    assert "claim-root" in out["raw_last_line"]


def test_other_weights_stop_a_prove_that_is_no_control(adapter: ModuleType) -> None:
    c = commit(adapter)
    change_model(adapter)
    with pytest.raises(SystemExit):
        prove(adapter, c, PROMPTS[:1])
    assert not list(adapter.host("/io").glob("proofs/req-*"))


@pytest.mark.parametrize("damage", ["flip", "truncate", "empty"])
def test_a_damaged_proof_is_never_accepted(
    adapter: ModuleType, proved: dict[str, Any], damage: str
) -> None:
    path = proof_part(adapter)
    data = path.read_bytes()
    seal = data.rindex(b'"seal"') + 10
    flipped = data[:seal] + (b"0" if data[seal : seal + 1] != b"0" else b"1") + data[seal + 1 :]
    path.write_bytes({"flip": flipped, "truncate": data[: len(data) // 2], "empty": b""}[damage])
    out = verify(adapter, proved)
    assert out["verdict"] == ("reject" if damage == "flip" else "invalid_call")


def test_a_missing_proof_is_an_invalid_call(adapter: ModuleType, proved: dict[str, Any]) -> None:
    proof_part(adapter).unlink()
    out = verify(adapter, proved)
    assert (out["verdict"], out["raw_exit_code"]) == ("invalid_call", 2)


def test_a_proof_of_another_request_is_rejected(adapter: ModuleType) -> None:
    s = session(adapter, PROMPTS[:2])
    out = verify(adapter, {
        "commitment_id": s["commit"]["commitment_id"],
        "verifier_files": recorded(adapter, s["commit"]), "request": PROMPTS[0],
        "claimed_output": s["prove"]["proofs"][0]["claimed_output"],
        "proof_dir": "/io/proofs/req-1"})  # fmt: skip
    assert out["verdict"] == "reject"


# ------------------------------------------------------------------ the verdict of each outcome


@pytest.mark.parametrize("word", REJECTED)
def test_each_refusal_of_the_statement_is_a_reject(
    adapter: ModuleType, proved: dict[str, Any], monkeypatch: pytest.MonkeyPatch, word: str
) -> None:
    monkeypatch.setenv("IPROOFS_ZKVM_STUB", f"refuse:{word}")
    out = verify(adapter, proved)
    assert (out["verdict"], out["raw_exit_code"]) == ("reject", 1)


def test_a_crash_is_no_verdict(
    adapter: ModuleType, proved: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IPROOFS_ZKVM_STUB", "panic")
    out = verify(adapter, proved)
    assert (out["verdict"], out["raw_exit_code"]) == ("no_verdict", 101)


def test_success_without_the_word_stops_the_adapter(
    adapter: ModuleType, proved: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IPROOFS_ZKVM_STUB", "silent")
    with pytest.raises(SystemExit):
        verify(adapter, proved)


@pytest.mark.parametrize(("code", "stdout"), [
    (0, ""),  # success with nothing said
    (0, "REFUSED proof: x\n"),  # the word and the code disagree
    (0, "VERIFIED\nmore\n"),  # VERIFIED is not the last line
    (0, "NOT VERIFIED\n"),
    (1, "VERIFIED\n"),
    (1, ""),
    (1, "REFUSED\n"),  # no reason
    (1, "REFUSED something-new: x\n"),  # a word the pinned source does not have
    (2, "VERIFIED\n"),  # exit 2: the command did not start
    (2, ""),
    (-9, "VERIFIED\n"),  # killed
])  # fmt: skip
def test_an_unknown_outcome_is_never_a_verdict_on_the_proof(
    adapter: ModuleType, code: int, stdout: str
) -> None:
    assert adapter.verdict_of(code, stdout, "") not in ("accept", "reject")


def test_accept_needs_the_code_and_the_word(adapter: ModuleType) -> None:
    assert adapter.verdict_of(0, "check: x\nVERIFIED\n", "") == "accept"


def test_a_refusal_of_several_lines_is_still_a_reject(adapter: ModuleType) -> None:
    """SP1's own error, quoted as the reason, may hold line breaks; and no text after a refusal can
    turn it into an accept."""
    said = "check: x\nREFUSED proof: SP1's verifier rejects the proof: a\nb\n"
    assert adapter.verdict_of(1, said, "") == "reject"
    assert adapter.verdict_of(0, "REFUSED proof: a\nVERIFIED\n", "") is None
    assert adapter.verdict_of(1, "REFUSED proof: a\nVERIFIED\n", "") == "reject"
