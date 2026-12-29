"""The adapter and the stub held to the real programs' own output (fixtures/README.md)."""

import re
from pathlib import Path
from types import ModuleType

import pytest
from zkvm_fixtures import PROMPTS, load, log, session

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    return load(tmp_path, monkeypatch)


@pytest.mark.parametrize(("case", "code", "verdict"), [
    ("honest", 0, "accept"), ("reply-changed", 1, "reject"), ("prompt-changed", 1, "reject"),
    ("weights-changed", 1, "reject"), ("proved-on-other-weights", 1, "reject"),
    ("bit-flipped", 1, "reject"), ("truncated", 1, "invalid_call"),
    ("missing", 2, "invalid_call")])  # fmt: skip
def test_verdicts_of_the_real_verifier(
    adapter: ModuleType, case: str, code: int, verdict: str
) -> None:
    folder = FIXTURES / "verifier"
    assert int((folder / f"{case}.exit").read_text()) == code
    out, err = ((folder / f"{case}.{end}").read_text() for end in ("out", "err"))
    assert adapter.verdict_of(code, out, err) == verdict


def shape(text: str) -> list[tuple[str, list[str]]]:
    """Each RESULT line's name and the names of its fields, in order."""
    lines = [ln.split(" ", 2) for ln in text.splitlines() if ln.startswith("RESULT ")]
    return [(name, re.findall(r"(\w+)=", rest)) for _, name, rest in lines]


def test_the_stub_prints_the_real_lines(adapter: ModuleType) -> None:
    """A stub that drifts from the real programs tests nothing: same lines, same fields."""
    session(adapter, PROMPTS)
    printed = {c["argv"][1]: adapter.host(f"/io/raw/{c['raw']}.out").read_text()
               for c in log(adapter) if c["argv"][0].endswith("/tensor")}  # fmt: skip
    for name in ("model-root", "card-session"):
        real = shape((FIXTURES / "prover" / f"{name}.out").read_text())
        assert real
        assert shape(printed[name]) == real
    real_request = (FIXTURES / "prover" / "model-request.out").read_text().splitlines()
    names = [ln.split()[0] for ln in real_request if not ln.startswith("#")]
    stubbed = [ln.split()[0] for ln in printed["model-request"].splitlines() if ln[0] != "#"]
    assert [*names, "prompt", "reply"] == stubbed
