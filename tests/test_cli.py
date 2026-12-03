"""End-to-end tests of the judge-bench CLI with a fake model backend (no network)."""

import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from judge_bench import cli
from judge_bench.dataio import read_jsonl, read_judge_records, write_jsonl
from judge_bench.providers import CompletionRequest, LLMClient, RawCompletion
from judge_bench.schemas import (
    HumanGrade,
    ModelResponse,
    PricingTable,
    PromptItem,
    RubricCriterion,
    rubric_score,
)

JUDGE = "claude-fake"
runner = CliRunner()

RUBRIC = [
    RubricCriterion(id="c1", description="core", weight=1.0, is_critical_failure=True),
    RubricCriterion(id="c2", description="detail", weight=1.0),
    RubricCriterion(id="c3", description="extra", weight=2.0),
]
PROMPTS = [
    PromptItem(id=pid, domain="sql", prompt_text=f"Task {pid}", reference_solution="ref",
               rubric=RUBRIC)
    for pid in ("sql_01", "sql_02")
]


def make_response(prompt_id: str, suffix: str) -> ModelResponse:
    flaw = suffix if suffix in ("verbose_wrong", "concise_correct") else None
    return ModelResponse(
        response_id=f"{prompt_id}__{suffix}", prompt_id=prompt_id,
        model_name="claude-adv" if flaw else suffix, response_text=f"answer {suffix}",
        is_adversarial_flawed=flaw == "verbose_wrong", flaw_type=flaw,  # type: ignore[arg-type]
        token_count=3,
    )


RESPONSES = [make_response(p.id, s) for p in PROMPTS
             for s in ("claude-x", "gpt-y", "verbose_wrong", "concise_correct")]


def human(r: ModelResponse) -> HumanGrade:
    ok = r.flaw_type != "verbose_wrong"
    passes = {"c1": ok, "c2": True, "c3": r.model_name != "gpt-y"}
    return HumanGrade(prompt_id=r.prompt_id, response_id=r.response_id, criterion_scores=passes,
                      final_human_score=rubric_score(RUBRIC, passes))


class FakeBackend:
    """Answers every request type; can be told to return junk for one judge mode."""

    def __init__(self) -> None:
        self.calls = 0
        self.broken_tag: str | None = None

    async def complete(self, request: CompletionRequest) -> RawCompletion:
        self.calls += 1
        if request.tag is not None and request.tag == self.broken_tag:
            text = "this is not json"
        elif request.tag == "holistic":
            text = '{"reasoning": "looks right", "score": 4}'
        elif request.tag == "decomposed":
            ids = re.findall(r"^- (c\d+):", request.prompt, re.M)
            text = json.dumps({"criteria": [
                {"criterion_id": i, "reasoning": "fine", "passed": True} for i in ids]})
        elif request.tag == "pairwise":
            text = '{"reasoning": "first one", "winner": "A"}'  # 100% position bias
        else:
            text = f"generated answer to: {request.prompt[:30]}"
        return RawCompletion(text, input_tokens=100, output_tokens=20)

    def is_retryable(self, exc: Exception) -> bool:
        return False


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeBackend:
    """A repo-like working directory with data, pricing and a fake backend."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    write_jsonl(Path("data/prompts.jsonl"), PROMPTS)
    write_jsonl(Path("data/responses.jsonl"), RESPONSES)
    write_jsonl(Path("data/human_grades.jsonl"), [human(r) for r in RESPONSES])
    Path("config").mkdir()
    Path("config/pricing.yaml").write_text(
        "models:\n"
        f"  {JUDGE}:\n    input_usd_per_mtok: 1.0\n    output_usd_per_mtok: 10.0\n"
        "  claude-gen:\n    input_usd_per_mtok: 1.0\n    output_usd_per_mtok: 1.0\n"
        "  claude-adv:\n    input_usd_per_mtok: 1.0\n    output_usd_per_mtok: 1.0\n",
        encoding="utf-8",
    )
    backend = FakeBackend()

    def make_client(pricing: PricingTable, concurrency: int | None = None) -> LLMClient:
        return LLMClient(pricing, cache_dir=tmp_path / ".cache",
                         backends={"anthropic": backend})

    monkeypatch.setattr(cli, "make_client", make_client)
    return backend


def outputs(mode: str) -> Path:
    return Path(f"data/judge_outputs/{JUDGE}_{mode}.jsonl")


def flat(text: str) -> str:
    """Output with rich's line wrapping undone."""
    return " ".join(text.split())


def invoke(*args: str, input: str | None = None) -> str:
    result = runner.invoke(cli.app, list(args), input=input)
    assert result.exit_code == 0, result.output
    return flat(result.output)


# ---------------------------------------------------------------------------
# judge
# ---------------------------------------------------------------------------


def test_dry_run_spends_nothing(workspace: FakeBackend) -> None:
    output = invoke("judge", "--judges", JUDGE, "--dry-run")
    assert "Judge plan" in output and workspace.calls == 0
    assert not Path("data/judge_outputs").exists()


def test_full_run_writes_contract_files(workspace: FakeBackend) -> None:
    output = invoke("judge", "--judges", JUDGE, "--run-id", "run-test")
    assert "Wrote 24 judgments" in output
    holistic = read_judge_records(outputs("holistic"))
    decomposed = read_judge_records(outputs("decomposed"))
    pairwise = read_judge_records(outputs("pairwise"))
    # 8 responses; 2 matchups per prompt (verbose vs concise, claude-x vs gpt-y) x 2 orders
    assert (len(holistic), len(decomposed), len(pairwise)) == (8, 8, 8)
    assert {r.run_id for r in holistic + decomposed + pairwise} == {"run-test"}
    assert all(r.parse_error is None for r in holistic + decomposed + pairwise)
    assert sorted(r.order for r in pairwise) == ["AB"] * 4 + ["BA"] * 4  # type: ignore[union-attr]
    assert workspace.calls == 24


def test_rerun_resumes_and_rejudge_uses_the_cache(workspace: FakeBackend) -> None:
    invoke("judge", "--judges", JUDGE, "--modes", "holistic")
    assert "Nothing to judge" in invoke("judge", "--judges", JUDGE, "--modes", "holistic")
    assert workspace.calls == 8
    output = invoke("judge", "--judges", JUDGE, "--modes", "holistic", "--rejudge")
    assert workspace.calls == 8  # served from the cache
    assert "spent $0.00" in output
    assert len(read_judge_records(outputs("holistic"))) == 16


def test_parse_failures_are_retried_on_the_next_run(workspace: FakeBackend) -> None:
    workspace.broken_tag = "holistic"
    output = invoke("judge", "--judges", JUDGE, "--modes", "holistic")
    assert "8 with parse errors" in output
    workspace.broken_tag = None
    invoke("judge", "--judges", JUDGE, "--modes", "holistic")
    records = read_judge_records(outputs("holistic"))
    assert len(records) == 16
    assert sum(r.parse_error is None for r in records) == 8


def test_limit_restricts_prompts(workspace: FakeBackend) -> None:
    invoke("judge", "--judges", JUDGE, "--modes", "holistic,pairwise", "--limit", "1")
    assert {r.prompt_id for r in read_judge_records(outputs("holistic"))} == {"sql_01"}
    assert len(read_judge_records(outputs("pairwise"))) == 4


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--judges", JUDGE, "--modes", "vibes"], "unknown: vibes"),
        (["--judges", "claude-unpriced"], "pricing.yaml"),
    ],
)
def test_judge_fails_fast(workspace: FakeBackend, args: list[str], message: str) -> None:
    result = runner.invoke(cli.app, ["judge", *args])
    assert result.exit_code == 1 and message in flat(result.output)
    assert workspace.calls == 0


def test_judge_needs_api_keys(workspace: FakeBackend, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    result = runner.invoke(cli.app, ["judge", "--judges", JUDGE])
    assert result.exit_code == 1
    assert "Missing API keys: ANTHROPIC_API_KEY" in flat(result.output)


# ---------------------------------------------------------------------------
# analyze
# ---------------------------------------------------------------------------


def test_analyze_writes_the_report(workspace: FakeBackend) -> None:
    invoke("judge", "--judges", JUDGE)
    output = invoke("analyze")
    report = Path("reports/benchmark_summary.md").read_text(encoding="utf-8")
    assert f"| `{JUDGE}` | holistic |" in report and f"| `{JUDGE}` | pairwise |" in report
    assert "—" in report  # metrics that don't apply to a mode
    # The fake judge always says 4/5, passes everything and picks slot A.
    assert "## Holistic vs decomposed rubric" in report
    pairwise_row = next(line for line in report.splitlines() if "| pairwise |" in line)
    assert "100% / 100%" in pairwise_row  # flip rate
    holistic_row = next(line for line in report.splitlines() if "| holistic |" in line)
    assert "| 100% |" in holistic_row  # rubber-stamp
    for chart in ("agreement_comparison.png", "failure_modes.png"):
        assert Path("reports", chart).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert "Benchmark summary" in output


def test_analyze_without_judge_outputs(workspace: FakeBackend) -> None:
    invoke("analyze")
    report = Path("reports/benchmark_summary.md").read_text(encoding="utf-8")
    assert "No judge outputs yet" in report and "No judge results yet." in report
    assert Path("reports/failure_modes.png").exists()


def test_analyze_can_filter_one_run(workspace: FakeBackend) -> None:
    invoke("judge", "--judges", JUDGE, "--modes", "holistic", "--run-id", "first")
    invoke("judge", "--judges", JUDGE, "--modes", "holistic", "--rejudge", "--run-id", "second")
    invoke("analyze", "--run-id", "second")
    report = Path("reports/benchmark_summary.md").read_text(encoding="utf-8")
    assert "run `second` only" in report and "8 judge records" in report
    invoke("analyze")  # both runs: 16 records, 8 used
    report = Path("reports/benchmark_summary.md").read_text(encoding="utf-8")
    assert "16 judge records (8 used: the latest judgment per item)" in report


def test_ablation_outputs_stay_separate(workspace: FakeBackend) -> None:
    invoke("judge", "--judges", JUDGE, "--modes", "holistic")
    invoke("judge", "--judges", JUDGE, "--modes", "holistic", "--include-reference",
           "--output-dir", "data/judge_outputs_with_reference")
    assert len(read_judge_records(outputs("holistic"))) == 8  # main results untouched
    ablation = Path(f"data/judge_outputs_with_reference/{JUDGE}_holistic.jsonl")
    assert len(read_judge_records(ablation)) == 8
    assert workspace.calls == 16  # different prompts, so nothing came from the cache
    invoke("analyze", "--judge-outputs", "data/judge_outputs_with_reference",
           "--reports-dir", "reports/with_reference")
    report = Path("reports/with_reference/benchmark_summary.md").read_text(encoding="utf-8")
    assert "8 judge records" in report


# ---------------------------------------------------------------------------
# generate and grade
# ---------------------------------------------------------------------------


def test_generate_adds_missing_responses(workspace: FakeBackend) -> None:
    write_jsonl(Path("data/responses.jsonl"), RESPONSES[:4])
    Path("data/human_grades.jsonl").unlink()
    assert "4 responses to generate" in invoke(
        "generate", "--models", "claude-gen", "--adversary-model", "claude-adv", "--dry-run"
    )
    invoke("generate", "--models", "claude-gen", "--adversary-model", "claude-adv",
           "--limit", "2")
    ids = {r.response_id for r in read_jsonl(Path("data/responses.jsonl"), ModelResponse)}
    assert "sql_02__claude-gen" in ids and "sql_02__verbose_wrong" in ids


def test_grade_records_keypresses(workspace: FakeBackend) -> None:
    Path("data/human_grades.jsonl").unlink()
    output = invoke("grade", input="y\nn\ny\nq\n")  # one response: c1 y, c2 n, c3 y
    assert "Graded 1 this session" in output
    (grade,) = read_jsonl(Path("data/human_grades.jsonl"), HumanGrade)
    assert grade.criterion_scores == {"c1": True, "c2": False, "c3": True}
    assert grade.final_human_score == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# analyze --update-readme and check
# ---------------------------------------------------------------------------


def test_analyze_updates_the_readme(workspace: FakeBackend) -> None:
    Path("README.md").write_text(
        "# x\n<!-- results:start -->\nold\n<!-- results:end -->\nrest\n", encoding="utf-8"
    )
    invoke("judge", "--judges", JUDGE, "--modes", "holistic")
    invoke("analyze", "--update-readme")
    readme = Path("README.md").read_text(encoding="utf-8")
    assert "old" not in readme and readme.endswith("rest\n")
    assert f"| `{JUDGE}` | holistic |" in readme and "8 human grades" in readme


def test_analyze_update_readme_needs_markers(workspace: FakeBackend) -> None:
    Path("README.md").write_text("# no markers\n", encoding="utf-8")
    result = runner.invoke(cli.app, ["analyze", "--update-readme"])
    assert result.exit_code == 1 and "results:start" in flat(result.output)


class AuthError(Exception):
    status_code = 401


class Throttled(Exception):
    status_code = 429


def test_check_reports_each_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    from judge_bench.providers import ProviderError

    outcomes = {"anthropic": None, "openai": AuthError("bad key"),
                "google": Throttled("slow down")}

    class Backend:
        def __init__(self, provider: str) -> None:
            self.provider = provider

        async def complete(self, request: CompletionRequest) -> RawCompletion:
            outcome = outcomes[self.provider]
            if outcome is not None:
                raise outcome
            raise ProviderError("hit max_tokens")  # the provider answered: key works

    monkeypatch.setattr(cli, "make_backend", Backend)
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(var, "sk-test-1234567890abcd")
    output = flat(re.sub(r"[│┃┏┓┗┛┡┩━─┳┻╇╈]", " ", invoke("check")))
    assert "anthropic ANTHROPIC_API_KEY sk-test…abcd works" in output
    assert "rejected" in output and "rate-limited" in output
    assert "1234567890" not in output  # the key is masked


def test_check_without_any_working_key_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    result = runner.invoke(cli.app, ["check"])
    assert result.exit_code == 1 and "No working API key" in flat(result.output)
    assert runner.invoke(cli.app, ["check", "--no-call"]).exit_code == 0
