"""Reading and writing judge-bench data files (CONTRACT.md §1 and §3.1).

All JSON is validated in JSON mode, so strict typing applies exactly as it does to
LLM output: `"4"` is not an int.
"""

import json
import logging
import math
from collections.abc import Callable, Iterable, Iterator, Mapping
from functools import lru_cache
from pathlib import Path
from typing import TypeVar

import tiktoken
import yaml
from pydantic import BaseModel, ValidationError

from judge_bench.schemas import (
    JUDGE_RECORD_ADAPTER,
    HumanGrade,
    JudgeMode,
    JudgeRecord,
    ModelResponse,
    PricingTable,
    PromptItem,
    rubric_score,
    sanitize_model_name,
)

logger = logging.getLogger(__name__)

M = TypeVar("M", bound=BaseModel)
T = TypeVar("T")

TOKENIZER = "o200k_base"
SCORE_TOLERANCE = 1e-9


class DataFileError(ValueError):
    """A data file is malformed or inconsistent; the message names the file (and line)."""


# ---------------------------------------------------------------------------
# Generic JSONL
# ---------------------------------------------------------------------------


def _iter_lines(path: Path) -> Iterator[tuple[int, str]]:
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if line.strip():
                yield lineno, line


def _read(path: Path, parse: Callable[[str], T]) -> list[T]:
    items: list[T] = []
    for lineno, line in _iter_lines(path):
        try:
            items.append(parse(line))
        except ValidationError as exc:
            raise DataFileError(f"{path}:{lineno}: {exc}") from exc
    return items


def read_jsonl(path: Path, model: type[M]) -> list[M]:
    """Read one `model` per non-blank line. Errors report `path:line`."""
    return _read(path, model.model_validate_json)


def read_judge_records(path: Path) -> list[JudgeRecord]:
    """Read a judge output file; each line's `mode` selects the record type."""
    return _read(path, JUDGE_RECORD_ADAPTER.validate_json)


def write_jsonl(path: Path, items: Iterable[BaseModel]) -> None:
    """Write one `model_dump_json()` per line, creating parent directories.

    The file is replaced atomically, so a crash never leaves it half-written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(item.model_dump_json())
            f.write("\n")
    tmp.replace(path)


def append_jsonl(path: Path, items: Iterable[BaseModel]) -> None:
    """Append one `model_dump_json()` per line (flushed), creating parent directories.
    Used for judge outputs so a crash never loses finished records."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for item in items:
            f.write(item.model_dump_json())
            f.write("\n")
        f.flush()


def judge_output_path(out_dir: Path, judge_model: str, mode: JudgeMode) -> Path:
    """`<out_dir>/<judge_model>_<mode>.jsonl`, with the model name sanitized [A8]."""
    return out_dir / f"{sanitize_model_name(judge_model)}_{mode}.jsonl"


# ---------------------------------------------------------------------------
# Input loaders with cross-file checks
# ---------------------------------------------------------------------------


def load_prompts(path: Path) -> dict[str, PromptItem]:
    """Load the test bank keyed by prompt id; ids must be unique (§1.1)."""
    prompts: dict[str, PromptItem] = {}
    for prompt in read_jsonl(path, PromptItem):
        if prompt.id in prompts:
            raise DataFileError(f"{path}: duplicate prompt id {prompt.id!r}")
        prompts[prompt.id] = prompt
    return prompts


def load_responses(path: Path, prompts: Mapping[str, PromptItem]) -> dict[str, ModelResponse]:
    """Load responses keyed by response_id; ids unique, prompt ids known (§1.2)."""
    responses: dict[str, ModelResponse] = {}
    for response in read_jsonl(path, ModelResponse):
        if response.response_id in responses:
            raise DataFileError(f"{path}: duplicate response_id {response.response_id!r}")
        if response.prompt_id not in prompts:
            raise DataFileError(
                f"{path}: response {response.response_id!r} has unknown prompt_id "
                f"{response.prompt_id!r}"
            )
        responses[response.response_id] = response
    return responses


def load_human_grades(
    path: Path,
    prompts: Mapping[str, PromptItem],
    responses: Mapping[str, ModelResponse],
) -> dict[str, HumanGrade]:
    """Load human grades keyed by response_id (§1.3).

    `criterion_scores` must cover exactly the prompt's rubric. `final_human_score` is
    recomputed with the shared scoring function; if the stored value differs, a
    warning is logged and the recomputed value is used [A2].
    """
    grades: dict[str, HumanGrade] = {}
    for grade in read_jsonl(path, HumanGrade):
        prompt = prompts.get(grade.prompt_id)
        if prompt is None:
            raise DataFileError(f"{path}: unknown prompt_id {grade.prompt_id!r}")
        if grade.response_id not in responses:
            raise DataFileError(f"{path}: unknown response_id {grade.response_id!r}")
        if grade.response_id in grades:
            raise DataFileError(f"{path}: duplicate grade for {grade.response_id!r}")
        try:
            score = rubric_score(prompt.rubric, grade.criterion_scores)
        except ValueError as exc:
            raise DataFileError(f"{path}: grade for {grade.response_id!r}: {exc}") from exc
        if not math.isclose(score, grade.final_human_score, abs_tol=SCORE_TOLERANCE):
            logger.warning(
                "%s: final_human_score for %s is %s but the rubric gives %s; using %s",
                path,
                grade.response_id,
                grade.final_human_score,
                score,
                score,
            )
            grade = grade.model_copy(update={"final_human_score": score})
        grades[grade.response_id] = grade
    return grades


def load_pricing(path: Path) -> PricingTable:
    """Load config/pricing.yaml [A7]."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        # Validate in JSON mode so strictness matches every other data file.
        return PricingTable.model_validate_json(json.dumps(raw))
    except ValidationError as exc:
        raise DataFileError(f"{path}: {exc}") from exc


# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding(TOKENIZER)


def count_tokens(text: str) -> int:
    """Length of a response in tokens, for `ModelResponse.token_count`.

    Always uses the same tokenizer, whichever model wrote the text, so lengths are
    comparable across models. Not used for cost (§1.2).
    """
    return len(_encoding().encode(text, disallowed_special=()))
