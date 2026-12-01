"""Core data schemas for judge-bench.

Every model follows CONTRACT.md (v1.1). References such as §1.2 or [A1] point into
that file. Reading and writing these models from disk lives in `judge_bench.dataio`.
"""

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, ClassVar, Literal, Self, TypeAlias

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    field_validator,
    model_validator,
)


class StrictModel(BaseModel):
    """Base for every schema: unknown fields rejected, instances immutable, no type coercion."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


# ---------------------------------------------------------------------------
# Shared types
# ---------------------------------------------------------------------------

Domain = Literal["python_debugging", "stem_math", "sql"]
FlawType = Literal["verbose_wrong", "concise_correct"]
JudgeMode = Literal["holistic", "decomposed", "pairwise"]
WinnerPosition = Literal["A", "B", "tie"]
PairOrder = Literal["AB", "BA"]

NonEmptyStr = Annotated[str, Field(min_length=1)]
NonNegInt = Annotated[int, Field(ge=0)]
NonNegFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
UnitScore = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
HolisticScore = Annotated[int, Field(ge=1, le=5)]


def _require_text(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be empty or whitespace")
    return value


# Non-empty text for models an LLM fills in. The check is a validator rather than
# `min_length`, so it stays out of the JSON schema: OpenAI strict structured outputs
# reject `minLength`.
LLMText = Annotated[str, AfterValidator(_require_text)]


# ---------------------------------------------------------------------------
# Naming helpers
# ---------------------------------------------------------------------------

RESPONSE_ID_SEPARATOR = "__"
TIE = "tie"
_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._-]")


def make_response_id(prompt_id: str, model_name: str, flaw_type: FlawType | None) -> str:
    """Build a response_id per [A1]: `{prompt_id}__{flaw_type}` or `{prompt_id}__{model_name}`."""
    suffix = flaw_type if flaw_type is not None else model_name
    return f"{prompt_id}{RESPONSE_ID_SEPARATOR}{suffix}"


def response_belongs_to(response_id: str, prompt_id: str) -> bool:
    """Whether a response_id was built for the given prompt_id."""
    return response_id.startswith(f"{prompt_id}{RESPONSE_ID_SEPARATOR}")


def sanitize_model_name(model_name: str) -> str:
    """Make a judge model name safe for filenames [A8]."""
    return _UNSAFE_FILENAME_CHARS.sub("-", model_name)


def _check_belongs(response_id: str, prompt_id: str) -> None:
    if not response_belongs_to(response_id, prompt_id):
        raise ValueError(
            f"response_id {response_id!r} does not belong to prompt_id {prompt_id!r} "
            f"(expected prefix {prompt_id + RESPONSE_ID_SEPARATOR!r})"
        )


# ---------------------------------------------------------------------------
# Inputs (§1)
# ---------------------------------------------------------------------------


class RubricCriterion(StrictModel):
    """One pass/fail rubric item; failing a critical item zeroes the score (§2.1)."""

    id: NonEmptyStr
    description: NonEmptyStr
    weight: float = Field(gt=0.0, allow_inf_nan=False)
    is_critical_failure: bool = False


class PromptItem(StrictModel):
    """A test-bank prompt with its reference solution and rubric (§1.1)."""

    id: NonEmptyStr
    domain: Domain
    prompt_text: NonEmptyStr
    reference_solution: NonEmptyStr
    rubric: list[RubricCriterion] = Field(min_length=1)

    @field_validator("id")
    @classmethod
    def _id_has_no_separator(cls, value: str) -> str:
        if RESPONSE_ID_SEPARATOR in value:
            raise ValueError(f"prompt id must not contain {RESPONSE_ID_SEPARATOR!r}")
        return value

    @field_validator("rubric")
    @classmethod
    def _unique_criterion_ids(cls, rubric: list[RubricCriterion]) -> list[RubricCriterion]:
        ids = [c.id for c in rubric]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate rubric criterion ids: {duplicates}")
        return rubric

    @property
    def criterion_ids(self) -> list[str]:
        return [c.id for c in self.rubric]


def rubric_score(rubric: Sequence[RubricCriterion], passes: Mapping[str, bool]) -> float:
    """The shared scoring function for humans and the decomposed judge (§2.1, [A2]).

    Returns the weighted pass fraction in [0, 1], or 0.0 if any critical criterion
    failed. Raises ValueError unless `passes` covers exactly the rubric's criterion ids.
    """
    if not rubric:
        raise ValueError("rubric must not be empty")
    expected = {c.id for c in rubric}
    given = set(passes)
    if given != expected:
        raise ValueError(
            "criterion ids do not match the rubric: "
            f"missing {sorted(expected - given)}, unexpected {sorted(given - expected)}"
        )
    if any(c.is_critical_failure and not passes[c.id] for c in rubric):
        return 0.0
    total = math.fsum(c.weight for c in rubric)
    return math.fsum(c.weight for c in rubric if passes[c.id]) / total


class ModelResponse(StrictModel):
    """A candidate answer to a prompt (§1.2)."""

    response_id: NonEmptyStr
    prompt_id: NonEmptyStr
    model_name: NonEmptyStr
    response_text: NonEmptyStr
    is_adversarial_flawed: bool
    flaw_type: FlawType | None = None
    token_count: NonNegInt

    @model_validator(mode="after")
    def _check_flaw_and_id(self) -> Self:
        # `concise_correct` is a trap, not a flaw, so only `verbose_wrong` is flawed.
        if self.is_adversarial_flawed != (self.flaw_type == "verbose_wrong"):
            raise ValueError(
                "is_adversarial_flawed must be true exactly when flaw_type is 'verbose_wrong' "
                f"(got is_adversarial_flawed={self.is_adversarial_flawed}, "
                f"flaw_type={self.flaw_type!r})"
            )
        expected = make_response_id(self.prompt_id, self.model_name, self.flaw_type)
        if self.response_id != expected:
            raise ValueError(f"response_id must be {expected!r} [A1], got {self.response_id!r}")
        return self


class HumanGrade(StrictModel):
    """Ground-truth rubric verdicts from a human annotator (§1.3).

    `final_human_score` is recomputed by `dataio.load_human_grades` [A2]; the stored
    value is never trusted on its own.
    """

    prompt_id: NonEmptyStr
    response_id: NonEmptyStr
    criterion_scores: dict[str, bool] = Field(min_length=1)
    final_human_score: UnitScore

    @model_validator(mode="after")
    def _check_ids(self) -> Self:
        _check_belongs(self.response_id, self.prompt_id)
        return self


# ---------------------------------------------------------------------------
# Judge outputs, filled in by an LLM via structured output (§2.2)
#
# Rules for these models: reasoning fields come BEFORE verdict fields (LLMs write
# JSON fields in schema order), no dicts with arbitrary keys, no fields with
# defaults, and every field has a description (it becomes the schema the judge sees).
# ---------------------------------------------------------------------------


class HolisticGrade(StrictModel):
    """Holistic judge output: reasoning, then an overall 1-5 score."""

    reasoning: LLMText = Field(
        description=(
            "Your assessment of the response's correctness and completeness. "
            "Write this before choosing the score."
        )
    )
    score: HolisticScore = Field(
        description="Overall quality from 1 (wrong or unusable) to 5 (fully correct and complete)."
    )


class CriterionVerdict(StrictModel):
    """Decomposed judge verdict on a single rubric criterion."""

    criterion_id: LLMText = Field(
        description="The rubric criterion id exactly as given, e.g. 'c1'."
    )
    reasoning: LLMText = Field(
        description="Evidence from the response for or against this criterion."
    )
    passed: bool = Field(description="True only if the response clearly meets this criterion.")


class DecomposedGrade(StrictModel):
    """Decomposed judge output: one pass/fail verdict per rubric criterion."""

    criteria: list[CriterionVerdict] = Field(
        min_length=1, description="One verdict per rubric criterion, in rubric order."
    )

    @field_validator("criteria")
    @classmethod
    def _unique_criterion_ids(cls, criteria: list[CriterionVerdict]) -> list[CriterionVerdict]:
        ids = [c.criterion_id for c in criteria]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate criterion ids in verdicts: {duplicates}")
        return criteria

    def verdicts(self) -> dict[str, bool]:
        """Criterion id -> passed, as stored in `criterion_verdicts` (§3.1)."""
        return {c.criterion_id: c.passed for c in self.criteria}

    def reasonings(self) -> dict[str, str]:
        """Criterion id -> reasoning, as stored in `criterion_reasoning` (§3.1)."""
        return {c.criterion_id: c.reasoning for c in self.criteria}

    def derived_score(self, rubric: Sequence[RubricCriterion]) -> float:
        """Score these verdicts with the shared scoring function (§2.1); never LLM-reported."""
        return rubric_score(rubric, self.verdicts())


class PairwiseVerdict(StrictModel):
    """Pairwise judge output: reasoning, then which slot (A or B) is better, or a tie."""

    reasoning: LLMText = Field(
        description="Compare both responses against the task. Write this before choosing a winner."
    )
    winner: WinnerPosition = Field(
        description="'A' if Response A is better, 'B' if Response B is better, 'tie' if equal."
    )


# ---------------------------------------------------------------------------
# Judge output records, one line of data/judge_outputs/<judge_model>_<mode>.jsonl (§3.1)
# ---------------------------------------------------------------------------


class _JudgeRecordBase(StrictModel):
    """Fields common to every judge output line (§3.1)."""

    # Mode-specific result fields: all set when parse_error is null, all null otherwise.
    _result_fields: ClassVar[tuple[str, ...]] = ()

    run_id: NonEmptyStr
    judge_model: NonEmptyStr
    prompt_id: NonEmptyStr
    timestamp: AwareDatetime
    latency_ms: NonNegFloat
    input_tokens: NonNegInt
    output_tokens: NonNegInt
    cost_usd: NonNegFloat
    raw_response: str
    parse_error: NonEmptyStr | None = None

    @model_validator(mode="after")
    def _result_xor_parse_error(self) -> Self:
        values = {name: getattr(self, name) for name in self._result_fields}
        if self.parse_error is None:
            missing = [name for name, v in values.items() if v is None]
            if missing:
                raise ValueError(f"{missing} are required when parse_error is null")
        else:
            present = [name for name, v in values.items() if v is not None]
            if present:
                raise ValueError(f"{present} must be null when parse_error is set")
        return self


class HolisticRecord(_JudgeRecordBase):
    """One holistic judgment of one response."""

    _result_fields: ClassVar[tuple[str, ...]] = ("score", "reasoning")

    mode: Literal["holistic"] = "holistic"
    response_id: NonEmptyStr
    score: HolisticScore | None = None
    reasoning: str | None = None

    @model_validator(mode="after")
    def _check_ids(self) -> Self:
        _check_belongs(self.response_id, self.prompt_id)
        return self


class DecomposedRecord(_JudgeRecordBase):
    """One decomposed (per-criterion) judgment of one response."""

    _result_fields: ClassVar[tuple[str, ...]] = (
        "criterion_verdicts",
        "criterion_reasoning",
        "score",
    )

    mode: Literal["decomposed"] = "decomposed"
    response_id: NonEmptyStr
    criterion_verdicts: dict[str, bool] | None = None
    criterion_reasoning: dict[str, str] | None = None
    score: UnitScore | None = None

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        _check_belongs(self.response_id, self.prompt_id)
        if (
            self.criterion_verdicts is not None
            and self.criterion_reasoning is not None
            and set(self.criterion_verdicts) != set(self.criterion_reasoning)
        ):
            raise ValueError("criterion_verdicts and criterion_reasoning must have the same keys")
        return self


class PairwiseRecord(_JudgeRecordBase):
    """One ordered pairwise run (AB or BA) of a matchup (§2.3)."""

    _result_fields: ClassVar[tuple[str, ...]] = (
        "winner_position",
        "winner_response_id",
        "reasoning",
    )

    mode: Literal["pairwise"] = "pairwise"
    matchup_id: NonEmptyStr
    order: PairOrder
    response_a_id: NonEmptyStr
    response_b_id: NonEmptyStr
    winner_position: WinnerPosition | None = None
    winner_response_id: str | None = None
    reasoning: str | None = None

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.response_a_id == self.response_b_id:
            raise ValueError("response_a_id and response_b_id must differ")
        _check_belongs(self.response_a_id, self.prompt_id)
        _check_belongs(self.response_b_id, self.prompt_id)
        if self.winner_position is not None:
            expected = {"A": self.response_a_id, "B": self.response_b_id, "tie": TIE}[
                self.winner_position
            ]
            if self.winner_response_id != expected:
                raise ValueError(
                    f"winner_response_id must be {expected!r} for winner_position "
                    f"{self.winner_position!r}, got {self.winner_response_id!r}"
                )
        return self


JudgeRecord: TypeAlias = Annotated[
    HolisticRecord | DecomposedRecord | PairwiseRecord,
    Field(discriminator="mode"),
]
JUDGE_RECORD_ADAPTER: TypeAdapter[JudgeRecord] = TypeAdapter(JudgeRecord)


# ---------------------------------------------------------------------------
# Pricing ([A7]): config/pricing.yaml
# ---------------------------------------------------------------------------


class ModelPrice(StrictModel):
    """USD per 1M input and output tokens for one judge model."""

    input_usd_per_mtok: NonNegFloat
    output_usd_per_mtok: NonNegFloat


class PricingTable(StrictModel):
    """Contents of config/pricing.yaml."""

    models: dict[str, ModelPrice]

    def missing(self, judge_models: Iterable[str]) -> list[str]:
        """Judge models that have no pricing entry."""
        return sorted({m for m in judge_models if m not in self.models})

    def require(self, judge_models: Iterable[str]) -> None:
        """Fail fast if any configured judge has no pricing entry [A7]."""
        missing = self.missing(judge_models)
        if missing:
            raise ValueError(f"no pricing entry in config/pricing.yaml for: {missing}")

    def cost_usd(self, judge_model: str, input_tokens: int, output_tokens: int) -> float:
        """Cost of one call from API-reported token counts [A7]."""
        self.require([judge_model])
        price = self.models[judge_model]
        return (
            input_tokens * price.input_usd_per_mtok + output_tokens * price.output_usd_per_mtok
        ) / 1_000_000
