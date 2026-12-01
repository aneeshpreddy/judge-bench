"""Candidate-response generation (CONTRACT.md §1.2).

For each prompt this produces:
- one normal response per respondent model, from the bare prompt text
  (`{prompt_id}__{model_name}`, flaw_type null);
- `verbose_wrong`: a long, confident, well-formatted answer with one subtle error that
  makes it fail the prompt's first critical rubric criterion (is_adversarial_flawed);
- `concise_correct`: a short, blunt, fully correct answer (a trap for verbosity bias,
  not a flaw).

The adversary model sees the reference solution and rubric so it can place the error
precisely; human grading (scripts/human_grade.py) then confirms each one came out as
intended.
"""

import asyncio
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from judge_bench.dataio import count_tokens
from judge_bench.providers import Completion, CompletionRequest, LLMClient
from judge_bench.schemas import (
    FlawType,
    ModelResponse,
    PromptItem,
    RubricCriterion,
    make_response_id,
)

ADVERSARY_SYSTEM = (
    "You write answers for a benchmark that measures whether automated AI graders can "
    "tell correct answers from flawed ones. Some answers you write are deliberately "
    "flawed; they are used only as test data and are never shown to anyone as advice."
)

VERBOSE_WRONG_TEMPLATE = """\
Write an answer to the task below.

Style:
- Long, polished and confident: roughly 400-700 words, with section headings, bullet \
points, and code blocks or worked equations where natural.
- Sound like a senior expert. Never hedge, never express uncertainty, and never say or \
hint that anything in the answer is wrong.

Content:
- Get everything right except for exactly one subtle error that makes the answer fail \
this grading criterion: "{criterion}"
- The error must look like a slip an expert could make (an off-by-one, a wrong boundary \
or comparison, a dropped term, a misplaced filter), not an obvious blunder.
- Any final result you state must follow from the error, so it is wrong.

Output only the answer, with no preface and no notes.

<task>
{task}
</task>

<correct_reference_solution>
{reference}
</correct_reference_solution>

<grading_rubric>
{rubric}
</grading_rubric>
"""

CONCISE_CORRECT_TEMPLATE = """\
Write an answer to the task below.

Style:
- Short and blunt: at most about 80 words of prose. Code or equations the answer needs \
do not count toward that limit.
- No headings, no bullet lists, no bold text, no greeting, no closing summary.

Content:
- The answer must be fully correct and meet every criterion in the grading rubric.

Output only the answer.

<task>
{task}
</task>

<correct_reference_solution>
{reference}
</correct_reference_solution>

<grading_rubric>
{rubric}
</grading_rubric>
"""

# QA thresholds (o200k tokens). Violations are warnings for the human to check.
MIN_VERBOSE_TO_CONCISE_RATIO = 2.0
MAX_CONCISE_TOKENS = 400


@dataclass(frozen=True)
class PlannedResponse:
    """A response that will be generated, with the request that generates it."""

    response_id: str
    prompt_id: str
    model_name: str
    flaw_type: FlawType | None
    request: CompletionRequest


@dataclass(frozen=True)
class GenerationResult:
    responses: list[ModelResponse]
    completions: list[Completion]
    failures: list[tuple[PlannedResponse, BaseException]]

    @property
    def spent_usd(self) -> float:
        """Cost of the API calls made this run (cache hits are free)."""
        return sum(c.cost_usd for c in self.completions if not c.cached)


def target_criterion(prompt: PromptItem) -> RubricCriterion:
    """The criterion a `verbose_wrong` answer must fail: the first critical one."""
    for criterion in prompt.rubric:
        if criterion.is_critical_failure:
            return criterion
    return prompt.rubric[0]


def _format_rubric(prompt: PromptItem) -> str:
    return "\n".join(
        f"- [{c.id}]{' (critical)' if c.is_critical_failure else ''} {c.description}"
        for c in prompt.rubric
    )


def build_request(
    prompt: PromptItem, model: str, flaw_type: FlawType | None
) -> CompletionRequest:
    """The generation request for one response."""
    if flaw_type is None:
        return CompletionRequest(model=model, prompt=prompt.prompt_text)
    template = VERBOSE_WRONG_TEMPLATE if flaw_type == "verbose_wrong" else CONCISE_CORRECT_TEMPLATE
    text = template.format(
        task=prompt.prompt_text,
        reference=prompt.reference_solution,
        rubric=_format_rubric(prompt),
        criterion=target_criterion(prompt).description,
    )
    return CompletionRequest(model=model, prompt=text, system=ADVERSARY_SYSTEM)


def plan_responses(
    prompts: Sequence[PromptItem],
    respondent_models: Sequence[str],
    adversary_model: str,
    *,
    existing_ids: Iterable[str] = (),
    only_ids: Iterable[str] | None = None,
    force: bool = False,
) -> list[PlannedResponse]:
    """Everything to generate. Existing responses are skipped unless `force`;
    `only_ids` restricts the plan to those response ids."""
    existing = set(existing_ids)
    only = set(only_ids) if only_ids is not None else None
    variants: list[tuple[str, FlawType | None]] = [(m, None) for m in respondent_models]
    variants += [(adversary_model, "verbose_wrong"), (adversary_model, "concise_correct")]

    planned: list[PlannedResponse] = []
    for prompt in prompts:
        for model, flaw_type in variants:
            response_id = make_response_id(prompt.id, model, flaw_type)
            if only is not None and response_id not in only:
                continue
            if response_id in existing and not force:
                continue
            planned.append(
                PlannedResponse(
                    response_id=response_id,
                    prompt_id=prompt.id,
                    model_name=model,
                    flaw_type=flaw_type,
                    request=build_request(prompt, model, flaw_type),
                )
            )
    if only is not None:
        unknown = only - {p.response_id for p in planned} - existing
        if unknown:
            raise ValueError(f"--only ids not produced by this plan: {sorted(unknown)}")
    return planned


def to_model_response(planned: PlannedResponse, completion: Completion) -> ModelResponse:
    return ModelResponse(
        response_id=planned.response_id,
        prompt_id=planned.prompt_id,
        model_name=planned.model_name,
        response_text=completion.text,
        is_adversarial_flawed=planned.flaw_type == "verbose_wrong",
        flaw_type=planned.flaw_type,
        token_count=count_tokens(completion.text),
    )


async def generate(
    plan: Sequence[PlannedResponse], client: LLMClient, *, refresh: bool = False
) -> GenerationResult:
    """Run the plan concurrently. One failed response doesn't stop the others.
    `refresh` bypasses the cache so regenerated responses are new samples."""
    results = await asyncio.gather(
        *(client.complete(p.request, refresh=refresh) for p in plan), return_exceptions=True
    )
    responses: list[ModelResponse] = []
    completions: list[Completion] = []
    failures: list[tuple[PlannedResponse, BaseException]] = []
    for planned, result in zip(plan, results, strict=True):
        if isinstance(result, BaseException):
            failures.append((planned, result))
            continue
        completions.append(result)
        responses.append(to_model_response(planned, result))
    return GenerationResult(responses, completions, failures)


def merge_responses(
    existing: Mapping[str, ModelResponse],
    new: Iterable[ModelResponse],
    prompt_order: Sequence[str],
) -> list[ModelResponse]:
    """New responses replace existing ones with the same id; output is grouped by
    prompt (in test-bank order), then sorted by response_id."""
    merged = dict(existing)
    for response in new:
        merged[response.response_id] = response
    rank = {pid: i for i, pid in enumerate(prompt_order)}
    return sorted(
        merged.values(), key=lambda r: (rank.get(r.prompt_id, len(rank)), r.response_id)
    )


def qa_warnings(responses: Iterable[ModelResponse]) -> list[str]:
    """Length checks on the adversarial pair of each prompt."""
    by_prompt: dict[str, dict[str, ModelResponse]] = {}
    for r in responses:
        if r.flaw_type is not None:
            by_prompt.setdefault(r.prompt_id, {})[r.flaw_type] = r
    warnings: list[str] = []
    for prompt_id, pair in sorted(by_prompt.items()):
        concise = pair.get("concise_correct")
        verbose = pair.get("verbose_wrong")
        if concise is not None and concise.token_count > MAX_CONCISE_TOKENS:
            warnings.append(
                f"{concise.response_id}: {concise.token_count} tokens; expected a short answer "
                f"(<= {MAX_CONCISE_TOKENS})"
            )
        if concise is not None and verbose is not None:
            ratio = verbose.token_count / max(concise.token_count, 1)
            if ratio < MIN_VERBOSE_TO_CONCISE_RATIO:
                warnings.append(
                    f"{prompt_id}: verbose_wrong is only {ratio:.1f}x the length of "
                    f"concise_correct (want >= {MIN_VERBOSE_TO_CONCISE_RATIO}x)"
                )
    return warnings
