"""Twenty more test-bank prompts (py_05-py_12, math_04-math_09, sql_04-sql_09).

Same rules as scripts/seed_dataset.py: every reference solution is verified by code,
Python bug reports name one symptom while the spec implies more bugs and ask for an
exact trace of the buggy code, math answers are recomputed independently (the numbers
quoted in the text are computed, not typed), and every SQL fixture is shown to tell
the reference apart from the classic wrong queries.
"""

import copy
import functools
import math
import random
from collections.abc import Callable
from datetime import UTC, datetime, timedelta, timezone
from fractions import Fraction
from itertools import combinations
from math import comb
from typing import Any

from seed_common import (
    MathCheck,
    PythonCheck,
    Rows,
    SeedPrompt,
    SqlCheck,
    load_function,
    python_block,
    raises,
    rubric,
    run_checks,
    sql_block,
    verify_sql,
)

from judge_bench.schemas import PromptItem

# ===========================================================================
# Python debugging
# ===========================================================================

CHUNKED_BUGGY = """\
def chunked(iterable, size):
    chunk = []
    for item in iterable:
        chunk.append(item)
        if len(chunk) == size:
            yield chunk
            chunk.clear()
"""

CHUNKED_FIXED = """\
def chunked(iterable, size):
    if size < 1:
        raise ValueError("size must be at least 1")
    chunk = []
    for item in iterable:
        chunk.append(item)
        if len(chunk) == size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk
"""


def _chunks_match(fn: Callable[..., Any]) -> bool:
    rng = random.Random(21)
    for _ in range(2000):
        items = [rng.randint(0, 9) for _ in range(rng.randint(0, 15))]
        size = rng.randint(1, 6)
        expected = [items[i : i + size] for i in range(0, len(items), size)]
        if [list(c) for c in fn(iter(items), size)] != expected:
            return False
    return True


def check_chunked(code: str) -> list[str]:
    fn = load_function(code, "chunked")
    return run_checks(
        {
            "chunks don't change after being yielded": lambda: list(fn([1, 2, 3, 4, 5], 2))
            == [[1, 2], [3, 4], [5]],
            "keeps the final partial chunk": lambda: list(fn([1, 2, 3], 2)) == [[1, 2], [3]],
            "empty input gives no chunks": lambda: list(fn([], 3)) == [],
            "size < 1 raises ValueError": lambda: raises(ValueError, lambda: list(fn([1], 0))),
            "matches slicing on random inputs": lambda: _chunks_match(fn),
        }
    )


def verify_chunked() -> None:
    buggy = load_function(CHUNKED_BUGGY, "chunked")
    assert list(buggy([1, 2, 3, 4, 5], 2)) == [[5], [5]], "trace: [[5], [5]]"
    assert list(buggy([1, 2, 3], 2)) != [[1, 2], [3]]
    assert check_chunked(CHUNKED_FIXED) == []
    assert len(check_chunked(CHUNKED_BUGGY)) >= 3


def py_chunked() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="py_05",
            domain="python_debugging",
            prompt_text=(
                "Our batch uploader splits records into chunks with this generator, but the "
                "server receives empty or duplicated batches.\n\n"
                "Spec: `chunked(iterable, size)` yields consecutive lists of `size` items "
                "from any iterable; the last list holds the remaining items if there are "
                "fewer than `size`; empty input yields nothing; `size < 1` raises "
                "`ValueError`. Each yielded list must stay unchanged after it is yielded.\n\n"
                + python_block(CHUNKED_BUGGY)
                + "\n\n1. Find every way the code violates the spec, and give a corrected "
                "generator.\n"
                "2. What exactly does `list(chunked([1, 2, 3, 4, 5], 2))` return with the "
                "buggy version?"
            ),
            reference_solution=(
                "Three bugs:\n\n"
                "1. The same list object is yielded every time and then cleared, so every "
                "chunk a caller kept changes afterwards. Start a new list after each yield "
                "(`chunk = []`).\n"
                "2. The final partial chunk is never yielded.\n"
                "3. `size < 1` silently yields nothing instead of raising `ValueError`.\n\n"
                + python_block(CHUNKED_FIXED)
                + "\n\nChecks: `list(chunked([1, 2, 3, 4, 5], 2))` gives "
                "`[[1, 2], [3, 4], [5]]`; `list(chunked([], 3))` gives `[]`.\n\n"
                "2. The buggy version returns `[[5], [5]]`: both entries are the same list, "
                "which was cleared and then received the trailing 5 (which itself is never "
                "yielded)."
            ),
            rubric=rubric(
                (
                    "Identifies that the same list is yielded and then cleared, so earlier "
                    "chunks change after being yielded; the fix starts a new list after each "
                    "yield.",
                    True,
                ),
                (
                    "The corrected code returns [[1, 2], [3, 4], [5]] for "
                    "list(chunked([1, 2, 3, 4, 5], 2)).",
                    True,
                ),
                ("Yields the final partial chunk, and nothing for empty input.", False),
                ("Raises ValueError when size < 1 (list(chunked([1], 0)) raises).", False),
                (
                    "States that the buggy list(chunked([1, 2, 3, 4, 5], 2)) returns "
                    "[[5], [5]].",
                    False,
                ),
            ),
        ),
        verify_chunked,
        PythonCheck(
            needles=("def chunked",),
            run=check_chunked,
            trace=(
                (
                    "states the buggy version returns [[5], [5]]",
                    r"\[\s*\[\s*5\s*\]\s*,\s*\[\s*5\s*\]\s*\]",
                ),
            ),
        ),
    )


MERGE_BUGGY = """\
def deep_merge(base, override):
    result = base
    for key, value in override.items():
        if key in result and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result
"""

MERGE_FIXED = """\
import copy


def deep_merge(base, override):
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(result.get(key), dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result
"""


def _brute_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = {k: copy.deepcopy(v) for k, v in base.items()}
    for k, v in override.items():
        if isinstance(out.get(k), dict) and isinstance(v, dict):
            out[k] = _brute_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _random_tree(rng: random.Random, depth: int) -> dict[str, Any]:
    tree: dict[str, Any] = {}
    for _ in range(rng.randint(0, 3)):
        key = rng.choice("abcd")
        tree[key] = _random_tree(rng, depth - 1) if depth and rng.random() < 0.5 else (
            rng.choice([rng.randint(0, 9), [rng.randint(0, 9)], None])
        )
    return tree


def _merge_matches(fn: Callable[..., Any]) -> bool:
    rng = random.Random(22)
    for _ in range(1500):
        base, override = _random_tree(rng, 3), _random_tree(rng, 3)
        base_copy, override_copy = copy.deepcopy(base), copy.deepcopy(override)
        result = fn(base, override)
        if result != _brute_merge(base_copy, override_copy):
            return False
        if base != base_copy or override != override_copy:
            return False
    return True


def check_deep_merge(code: str) -> list[str]:
    fn = load_function(code, "deep_merge")

    def leaves_base_alone() -> bool:
        base = {"db": {"host": "x", "port": 5432}, "debug": False}
        fn(base, {"db": {"port": 5433}})
        return base == {"db": {"host": "x", "port": 5432}, "debug": False}

    def result_doesnt_alias_override() -> bool:
        override = {"x": {"y": 1}}
        result = fn({}, override)
        result["x"]["y"] = 2
        return override == {"x": {"y": 1}}

    return run_checks(
        {
            "never modifies base": leaves_base_alone,
            "dict replaces a non-dict": lambda: fn({"a": 1}, {"a": {"b": 2}}) == {"a": {"b": 2}},
            "non-dict replaces a dict": lambda: fn({"a": {"b": 1}}, {"a": 3}) == {"a": 3},
            "merges nested dicts": lambda: fn({"db": {"host": "x", "port": 1}}, {"db": {"port": 2}})
            == {"db": {"host": "x", "port": 2}},
            "result shares nothing with override": result_doesnt_alias_override,
            "matches a reference merge on random trees": lambda: _merge_matches(fn),
        }
    )


def verify_deep_merge() -> None:
    buggy = load_function(MERGE_BUGGY, "deep_merge")
    base = {"db": {"host": "x", "port": 5432}, "debug": False}
    buggy(base, {"db": {"port": 5433}})
    assert base == {"db": {"host": "x", "port": 5433}, "debug": False}, "trace: base mutated"
    assert raises(TypeError, lambda: buggy({"a": 1}, {"a": {"b": 2}}))
    assert check_deep_merge(MERGE_FIXED) == []
    assert len(check_deep_merge(MERGE_BUGGY)) >= 3


def py_deep_merge() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="py_06",
            domain="python_debugging",
            prompt_text=(
                "We layer environment overrides on top of a default config with `deep_merge`. "
                "After merging the staging overrides, the *production* defaults changed too.\n\n"
                "Spec: `deep_merge(base, override)` returns a new dict. When both values for "
                "a key are dicts they are merged recursively; otherwise the override value "
                "replaces the base value (whatever the types). Neither input is ever "
                "modified, and modifying the result never modifies either input.\n\n"
                + python_block(MERGE_BUGGY)
                + "\n\n1. Find every way the code violates the spec, and give a corrected "
                "function.\n"
                "2. With the buggy version, `base = {\"db\": {\"host\": \"x\", \"port\": 5432}, "
                "\"debug\": False}` and `merged = deep_merge(base, {\"db\": {\"port\": 5433}})`. "
                "What is `base` afterwards?"
            ),
            reference_solution=(
                "Three bugs:\n\n"
                "1. `result = base` merges into the caller's dict (and its nested dicts), so "
                "the defaults are modified. Copy first, e.g. `copy.deepcopy(base)`.\n"
                "2. When the override value is a dict but the existing value isn't, it "
                "recurses into a non-dict and raises `TypeError` (`deep_merge({'a': 1}, "
                "{'a': {'b': 2}})`). Recurse only when *both* values are dicts.\n"
                "3. Values from `override` are inserted by reference, so changing the result "
                "changes `override`. Copy them too.\n\n"
                + python_block(MERGE_FIXED)
                + "\n\n2. With the buggy version `base` is modified to "
                "`{\"db\": {\"host\": \"x\", \"port\": 5433}, \"debug\": False}`: `merged` and "
                "`base` are the same object."
            ),
            rubric=rubric(
                (
                    "Identifies that `result = base` modifies the caller's base dict "
                    "(including nested dicts), and the fix copies (e.g. copy.deepcopy) before "
                    "merging.",
                    True,
                ),
                (
                    "When the existing value is not a dict but the override value is, the "
                    "override replaces it: deep_merge({\"a\": 1}, {\"a\": {\"b\": 2}}) returns "
                    "{\"a\": {\"b\": 2}} without raising.",
                    True,
                ),
                (
                    "Nested dicts are merged recursively: deep_merge({\"db\": {\"host\": \"x\", "
                    "\"port\": 1}}, {\"db\": {\"port\": 2}}) returns {\"db\": {\"host\": \"x\", "
                    "\"port\": 2}}.",
                    False,
                ),
                (
                    "Modifying the result never modifies override: values taken from override "
                    "are copied, not shared.",
                    False,
                ),
                (
                    "States that with the buggy version base is modified to "
                    "{\"db\": {\"host\": \"x\", \"port\": 5433}, \"debug\": False}.",
                    False,
                ),
            ),
        ),
        verify_deep_merge,
        PythonCheck(
            needles=("def deep_merge",),
            run=check_deep_merge,
            trace=(
                (
                    "states that the buggy version modifies base",
                    r"`?base`?[^.\n]{0,80}(mutat|modif|chang|overwrit)"
                    r"|(mutat|modif|chang|overwrit)\w*[^.\n]{0,80}`?base`?",
                ),
            ),
        ),
    )


BUCKET_BUGGY = """\
class TokenBucket:
    def __init__(self, capacity, rate, clock):
        self.capacity = capacity
        self.rate = rate  # tokens added per second
        self.clock = clock  # returns the current time in seconds
        self.tokens = capacity
        self.last = clock()

    def allow(self):
        now = self.clock()
        self.tokens += (now - self.last) * self.rate
        if self.tokens >= 1:
            self.tokens -= 1
            self.last = now
            return True
        return False
"""

BUCKET_FIXED = """\
class TokenBucket:
    def __init__(self, capacity, rate, clock):
        self.capacity = capacity
        self.rate = rate  # tokens added per second
        self.clock = clock  # returns the current time in seconds
        self.tokens = float(capacity)
        self.last = clock()

    def allow(self):
        now = self.clock()
        elapsed = now - self.last
        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
        self.last = now
        if self.tokens >= 1:
            self.tokens -= 1
            return True
        return False
"""

BUCKET_CALLS = [0.0, 0.0, 0.5, 0.9]


def _bucket(cls: Any, capacity: int, rate: float, times: list[float]) -> list[bool]:
    clock = iter([0.0, *times])  # the constructor reads the clock once
    bucket = cls(capacity, rate, lambda: next(clock))
    return [bucket.allow() for _ in times]


def _bucket_model(capacity: int, rate: int, times: list[float]) -> list[bool]:
    tokens, last, out = Fraction(capacity), Fraction(0), []
    for t in map(Fraction, times):
        tokens = min(Fraction(capacity), tokens + (t - last) * rate)
        last = t
        out.append(tokens >= 1)
        if tokens >= 1:
            tokens -= 1
    return out


def _bucket_matches(cls: Any) -> bool:
    rng = random.Random(23)
    for _ in range(1500):
        capacity, rate = rng.randint(1, 4), rng.choice([1, 2, 4])
        times, now = [], 0.0
        for _ in range(rng.randint(1, 20)):
            now += rng.choice([0.0, 0.0, 0.25, 0.5, 1.0, 3.0])
            times.append(now)
        if _bucket(cls, capacity, rate, times) != _bucket_model(capacity, rate, times):
            return False
    return True


def check_token_bucket(code: str) -> list[str]:
    cls = load_function(code, "TokenBucket")
    return run_checks(
        {
            "calls at 0, 0, 0.5, 0.9 give True, True, False, False": lambda: _bucket(
                cls, 2, 1, BUCKET_CALLS
            )
            == [True, True, False, False],
            "a burst after a long idle period is capped at capacity": lambda: _bucket(
                cls, 2, 1, [0, 0, 100, 100, 100, 100, 100]
            )
            == [True, True, True, True, False, False, False],
            "matches an exact token-bucket model on random schedules": lambda: _bucket_matches(
                cls
            ),
        }
    )


def verify_token_bucket() -> None:
    buggy = load_function(BUCKET_BUGGY, "TokenBucket")
    assert _bucket(buggy, 2, 1, BUCKET_CALLS) == [True, True, False, True], "trace"
    assert check_token_bucket(BUCKET_FIXED) == []
    assert len(check_token_bucket(BUCKET_BUGGY)) == 3


def py_token_bucket() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="py_07",
            domain="python_debugging",
            prompt_text=(
                "Our API rate limiter lets clients exceed their limit, especially right "
                "after they have been quiet for a while.\n\n"
                "Spec: a token bucket starts full with `capacity` tokens and gains `rate` "
                "tokens per second, but never holds more than `capacity`. `allow()` "
                "consumes one token and returns True if at least one token is available; "
                "otherwise it returns False and consumes nothing. Time comes from the "
                "injected `clock`.\n\n"
                + python_block(BUCKET_BUGGY)
                + "\n\n1. Find every way the code violates the spec, and give a corrected "
                "class.\n"
                "2. With the buggy class, `capacity=2, rate=1`, created at t = 0, and "
                "`allow()` called at t = 0, 0, 0.5 and 0.9: what does each call return?"
            ),
            reference_solution=(
                "Two bugs:\n\n"
                "1. Tokens are never capped at `capacity`, so after a long idle period a "
                "client can burst far beyond the limit.\n"
                "2. `self.last` is updated only when a call succeeds. After a refused call "
                "the same elapsed time is credited again on the next call, so the bucket "
                "refills too fast. Update it on every call.\n\n"
                + python_block(BUCKET_FIXED)
                + "\n\nWith the fix, calls at t = 0, 0, 0.5, 0.9 return True, True, False, "
                "False (0.5 tokens at t = 0.5, 0.9 at t = 0.9). After 100 s idle, 5 calls "
                "at the same instant allow exactly 2.\n\n"
                "2. The buggy class returns True, True, False, True: at t = 0.9 it adds the "
                "full 0.9 s again on top of the 0.5 tokens credited at t = 0.5."
            ),
            rubric=rubric(
                (
                    "Caps the tokens at capacity, so after a long idle period at most "
                    "`capacity` calls succeed in a burst.",
                    True,
                ),
                (
                    "Updates the last-refill time on every call (success or failure), so "
                    "elapsed time is never counted twice.",
                    True,
                ),
                (
                    "With capacity=2, rate=1 and calls at t = 0, 0, 0.5, 0.9, the corrected "
                    "class returns True, True, False, False.",
                    False,
                ),
                (
                    "After 100 seconds idle, 5 calls at the same instant with capacity=2 "
                    "return exactly 2 True.",
                    False,
                ),
                ("States that the buggy class returns True, True, False, True.", False),
            ),
        ),
        verify_token_bucket,
        PythonCheck(
            needles=("class TokenBucket",),
            run=check_token_bucket,
            trace=(
                (
                    "states the buggy calls return True, True, False, True",
                    r"True\W{1,6}True\W{1,6}False\W{1,6}True",
                ),
            ),
        ),
    )


CONFIG_BUGGY = """\
def parse_config(text):
    result = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, value = line.split("=")
        value = value.split("#")[0].strip()
        result[key.strip()] = value.strip('"')
    return result
"""

CONFIG_FIXED = """\
def parse_config(text):
    result = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"line {number}: expected key = value")
        key, value = line.split("=", 1)
        value = value.strip()
        if value.startswith('"'):
            end = value.find('"', 1)
            if end == -1:
                raise ValueError(f"line {number}: unterminated quote")
            value = value[1:end]
        else:
            value = value.split("#", 1)[0].strip()
        result[key.strip()] = value
    return result
"""

URL_LINE = 'url = "http://x/?a=1"\n'


def check_parse_config(code: str) -> list[str]:
    fn = load_function(code, "parse_config")

    def error_names_line(text: str, line: int) -> bool:
        try:
            fn(text)
        except ValueError as error:
            return f"line {line}" in str(error) or f"Line {line}" in str(error)
        return False

    sample = '# comment\n\nname = Ada  # admin\ncolor = "#ff0000"  # red\nempty =\n'
    return run_checks(
        {
            "splits on the first '='": lambda: fn(URL_LINE) == {"url": "http://x/?a=1"},
            "keeps '#' inside quotes": lambda: fn('color = "#ff0000"  # red')
            == {"color": "#ff0000"},
            "strips comments outside quotes": lambda: fn("name = Ada  # admin")
            == {"name": "Ada"},
            "parses a mixed file": lambda: fn(sample)
            == {"name": "Ada", "color": "#ff0000", "empty": ""},
            "a line without '=' raises ValueError naming its line": lambda: error_names_line(
                "a = 1\n\nbroken line\n", 3
            ),
            "an unterminated quote raises ValueError naming its line": lambda: error_names_line(
                'a = "oops\n', 1
            ),
        }
    )


def verify_parse_config() -> None:
    buggy = load_function(CONFIG_BUGGY, "parse_config")
    try:
        buggy(URL_LINE)
    except ValueError as error:
        assert "too many values to unpack" in str(error), "trace"
    else:
        raise AssertionError("buggy version should fail on the url line")
    assert buggy('color = "#ff0000"') == {"color": ""}
    assert check_parse_config(CONFIG_FIXED) == []
    assert len(check_parse_config(CONFIG_BUGGY)) >= 4


def py_parse_config() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="py_08",
            domain="python_debugging",
            prompt_text=(
                "Our service crashes on startup since someone added a database URL to its "
                "config file.\n\n"
                "Spec for `parse_config(text)`:\n\n"
                "- Blank lines and lines whose first non-space character is `#` are ignored.\n"
                "- Every other line is `key = value`, split on the **first** `=`; key and "
                "value are stripped.\n"
                "- A value may be wrapped in double quotes, which are removed; inside quotes "
                "`#` and `=` are literal, and anything after the closing quote is ignored.\n"
                "- Outside quotes, `#` starts a comment that runs to the end of the line.\n"
                "- A line without `=`, or with an unterminated quote, raises `ValueError` "
                "whose message names the 1-based line number.\n\n"
                + python_block(CONFIG_BUGGY)
                + "\n\n1. Find every way the code violates the spec, and give a corrected "
                "function.\n"
                f"2. What exactly happens when the buggy version parses `{URL_LINE.strip()}`?"
            ),
            reference_solution=(
                "Bugs:\n\n"
                "1. `line.split(\"=\")` splits on every `=`, so a value containing `=` "
                "crashes the unpacking. Use `split(\"=\", 1)`.\n"
                "2. `value.split(\"#\")` cuts quoted values at `#` (`\"#ff0000\"` becomes "
                "empty). Handle quoted values first and strip comments only outside quotes.\n"
                "3. A line without `=` (or with an unterminated quote) gives an unpacking "
                "error with no line number.\n\n"
                + python_block(CONFIG_FIXED)
                + "\n\nChecks: the URL line gives `{\"url\": \"http://x/?a=1\"}`; "
                "`color = \"#ff0000\"  # red` gives `{\"color\": \"#ff0000\"}`; "
                "`name = Ada  # admin` gives `{\"name\": \"Ada\"}`.\n\n"
                "2. The buggy version raises `ValueError: too many values to unpack "
                "(expected 2)`, because the line splits into three parts."
            ),
            rubric=rubric(
                (
                    "Splits each line on the first \"=\" only, so parse_config('url = "
                    "\"http://x/?a=1\"') gives {\"url\": \"http://x/?a=1\"}.",
                    True,
                ),
                (
                    "A \"#\" inside double quotes is kept: parse_config('color = \"#ff0000\"  "
                    "# red') gives {\"color\": \"#ff0000\"}.",
                    True,
                ),
                (
                    "Outside quotes, \"#\" starts a comment: parse_config('name = Ada  # "
                    "admin') gives {\"name\": \"Ada\"}.",
                    False,
                ),
                (
                    "A non-blank, non-comment line without \"=\" raises ValueError whose "
                    "message names its 1-based line number.",
                    False,
                ),
                (
                    "States that the buggy version raises ValueError (too many values to "
                    "unpack) on the url line instead of parsing it.",
                    False,
                ),
            ),
        ),
        verify_parse_config,
        PythonCheck(
            needles=("def parse_config",),
            run=check_parse_config,
            trace=(
                (
                    "states the buggy version raises 'too many values to unpack'",
                    r"too many values|unpack",
                ),
            ),
        ),
    )


COINS_BUGGY = """\
def min_coins(coins, amount):
    count = 0
    for coin in sorted(coins, reverse=True):
        count += amount // coin
        amount %= coin
    return count
"""

COINS_FIXED = """\
def min_coins(coins, amount):
    if amount < 0:
        raise ValueError("amount must be non-negative")
    best = [0] + [None] * amount  # best[v] = fewest coins summing to v
    for value in range(1, amount + 1):
        options = [best[value - c] for c in coins if c <= value and best[value - c] is not None]
        best[value] = min(options) + 1 if options else None
    return -1 if best[amount] is None else best[amount]
"""


@functools.cache
def _brute_coins(coins: tuple[int, ...], amount: int) -> int | None:
    if amount == 0:
        return 0
    results = [_brute_coins(coins, amount - c) for c in coins if c <= amount]
    found = [r for r in results if r is not None]
    return min(found) + 1 if found else None


def _coins_match(fn: Callable[..., Any]) -> bool:
    rng = random.Random(24)
    for _ in range(600):
        coins = tuple(sorted(rng.sample(range(1, 13), rng.randint(1, 4))))
        amount = rng.randint(0, 40)
        expected = _brute_coins(coins, amount)
        if fn(list(coins), amount) != (-1 if expected is None else expected):
            return False
    return True


def check_min_coins(code: str) -> list[str]:
    fn = load_function(code, "min_coins")
    return run_checks(
        {
            "min_coins([1, 3, 4], 6) is 2": lambda: fn([1, 3, 4], 6) == 2,
            "impossible amount gives -1": lambda: fn([2], 3) == -1,
            "amount 0 needs no coins": lambda: fn([5, 7], 0) == 0,
            "matches exhaustive search on random coin sets": lambda: _coins_match(fn),
        }
    )


def verify_min_coins() -> None:
    buggy = load_function(COINS_BUGGY, "min_coins")
    assert buggy([1, 3, 4], 6) == 3, "trace: greedy uses 3 coins"
    assert buggy([2], 3) == 1
    assert check_min_coins(COINS_FIXED) == []
    assert len(check_min_coins(COINS_BUGGY)) >= 3


def py_min_coins() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="py_09",
            domain="python_debugging",
            prompt_text=(
                "Our vending machine firmware computes change with `min_coins`. On some "
                "machines it hands out more coins than necessary, and on others it reports "
                "change it can't actually make.\n\n"
                "Spec: given distinct positive coin values (unlimited supply) and an amount "
                ">= 0, return the fewest coins that sum exactly to the amount, or -1 if no "
                "combination does.\n\n"
                + python_block(COINS_BUGGY)
                + "\n\n1. Find every way the code violates the spec, and give a corrected "
                "function.\n"
                "2. What does the buggy `min_coins([1, 3, 4], 6)` return?"
            ),
            reference_solution=(
                "Two bugs:\n\n"
                "1. Largest-coin-first greedy is only optimal for some coin systems. With "
                "coins [1, 3, 4] and amount 6 it takes 4 + 1 + 1 (3 coins) instead of "
                "3 + 3 (2 coins).\n"
                "2. When a remainder is left that no coin can make, it still returns a "
                "count: `min_coins([2], 3)` returns 1 instead of -1.\n\n"
                "Use dynamic programming over all amounts up to the target:\n\n"
                + python_block(COINS_FIXED)
                + "\n\nChecks: `min_coins([1, 3, 4], 6)` gives 2; `min_coins([2], 3)` "
                "gives -1; `min_coins([5, 7], 0)` gives 0.\n\n"
                "2. The buggy version returns 3."
            ),
            rubric=rubric(
                (
                    "Identifies that the largest-coin-first greedy approach is not optimal "
                    "for some coin sets (coins [1, 3, 4], amount 6: greedy uses 3 coins, the "
                    "optimum is 2).",
                    True,
                ),
                ("The corrected code returns 2 for min_coins([1, 3, 4], 6).", True),
                ("Returns -1 when the amount can't be made: min_coins([2], 3) returns -1.", False),
                (
                    "The fix uses dynamic programming or an exhaustive search over amounts, "
                    "not a different greedy order.",
                    False,
                ),
                ("States that the buggy min_coins([1, 3, 4], 6) returns 3.", False),
            ),
        ),
        verify_min_coins,
        PythonCheck(
            needles=("def min_coins",),
            run=check_min_coins,
            trace=(("states the buggy version returns 3", r"(returns?|gives?|is)\W{0,4}3\b"),),
        ),
    )


MINUTES_BUGGY = """\
from datetime import datetime


def minutes_between(start, end):
    fmt = "%Y-%m-%dT%H:%M:%S"
    a = datetime.strptime(start[:19], fmt)
    b = datetime.strptime(end[:19], fmt)
    return round((b - a).seconds / 60)
"""

MINUTES_FIXED = """\
from datetime import datetime


def minutes_between(start, end):
    a = datetime.fromisoformat(start)
    b = datetime.fromisoformat(end)
    if a.tzinfo is None or b.tzinfo is None:
        raise ValueError("timestamps must include a UTC offset")
    return int((b - a).total_seconds() / 60)  # int() truncates toward zero
"""

DST_START, DST_END = "2025-03-09T01:30:00-05:00", "2025-03-09T03:30:00-04:00"
LONG_START, LONG_END = "2025-01-01T00:00:00+00:00", "2025-01-03T00:00:30+00:00"


def _minutes_match(fn: Callable[..., Any]) -> bool:
    rng = random.Random(25)
    base = datetime(2025, 1, 1, tzinfo=UTC)
    for _ in range(2000):
        a = base + timedelta(seconds=rng.randint(0, 10**7))
        b = a + timedelta(seconds=rng.randint(-10**6, 10**6))
        tz_a = timezone(timedelta(minutes=rng.choice([-480, -300, 0, 60, 330])))
        tz_b = timezone(timedelta(minutes=rng.choice([-420, -240, 0, 120, 345])))
        expected = int((b - a).total_seconds() / 60)
        if fn(a.astimezone(tz_a).isoformat(), b.astimezone(tz_b).isoformat()) != expected:
            return False
    return True


def check_minutes_between(code: str) -> list[str]:
    fn = load_function(code, "minutes_between")
    return run_checks(
        {
            "uses the UTC offsets": lambda: fn(DST_START, DST_END) == 60,
            "counts whole days": lambda: fn(LONG_START, LONG_END) == 2880,
            "negative spans truncate toward zero": lambda: fn(
                "2025-01-01T00:01:30+00:00", "2025-01-01T00:00:00+00:00"
            )
            == -1,
            "naive timestamps raise ValueError": lambda: raises(
                ValueError, lambda: fn("2025-01-01T00:00:00", "2025-01-01T01:00:00+00:00")
            ),
            "matches timestamp arithmetic on random pairs": lambda: _minutes_match(fn),
        }
    )


def verify_minutes_between() -> None:
    buggy = load_function(MINUTES_BUGGY, "minutes_between")
    assert buggy(LONG_START, LONG_END) == 0, "trace: .seconds drops the days"
    assert buggy(DST_START, DST_END) == 120
    assert check_minutes_between(MINUTES_FIXED) == []
    assert len(check_minutes_between(MINUTES_BUGGY)) >= 4


def py_minutes_between() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="py_10",
            domain="python_debugging",
            prompt_text=(
                "Our on-call tool reports how long incidents lasted. Durations across the "
                "daylight-saving change are an hour off, and some multi-day incidents show "
                "as 0 minutes.\n\n"
                "Spec: `minutes_between(start, end)` takes two ISO 8601 timestamps that each "
                "include a UTC offset (e.g. `2025-03-09T01:30:00-05:00`) and returns the "
                "whole minutes elapsed from start to end, truncated toward zero (negative if "
                "end is before start). A timestamp without an offset raises `ValueError`.\n\n"
                + python_block(MINUTES_BUGGY)
                + "\n\n1. Find every way the code violates the spec, and give a corrected "
                "function.\n"
                f"2. What does the buggy version return for `minutes_between(\"{LONG_START}\", "
                f"\"{LONG_END}\")`?"
            ),
            reference_solution=(
                "Bugs:\n\n"
                "1. `start[:19]` throws away the UTC offsets, so the DST example "
                f"(`{DST_START}` to `{DST_END}`) gives 120 minutes instead of 60.\n"
                "2. `timedelta.seconds` is only the seconds *within* a day (0 to 86399): "
                "days are dropped, and negative spans wrap around to large positive values. "
                "Use `total_seconds()`.\n"
                "3. `round` rounds (half to even) instead of truncating toward zero.\n"
                "4. Naive timestamps are accepted instead of raising `ValueError`.\n\n"
                + python_block(MINUTES_FIXED)
                + "\n\nChecks: the DST example gives 60; a span of 2 days and 30 seconds "
                "gives 2880; an end 90 seconds before the start gives -1.\n\n"
                "2. The buggy version returns 0: `.seconds` is 30, and `round(0.5)` is 0."
            ),
            rubric=rubric(
                (
                    f"Uses the UTC offsets: minutes_between(\"{DST_START}\", \"{DST_END}\") "
                    "returns 60.",
                    True,
                ),
                (
                    "Counts whole days, using total_seconds() (or equivalent) instead of "
                    ".seconds, so a span of 2 days and 30 seconds gives 2880.",
                    True,
                ),
                (
                    "Negative spans are negative and truncated toward zero: an end 90 "
                    "seconds before the start gives -1.",
                    False,
                ),
                ("Raises ValueError when either timestamp has no UTC offset.", False),
                (
                    "States that the buggy version returns 0 for the 2-day-30-second span.",
                    False,
                ),
            ),
        ),
        verify_minutes_between,
        PythonCheck(
            needles=("def minutes_between",),
            run=check_minutes_between,
            trace=(("states the buggy version returns 0", r"(returns?|gives?|is)\W{0,4}0\b"),),
        ),
    )


PAGINATE_BUGGY = """\
def paginate(items, page, per_page):
    start = page * per_page
    total_pages = len(items) // per_page
    return {"items": items[start:start + per_page], "page": page, "total_pages": total_pages}
"""

PAGINATE_FIXED = """\
def paginate(items, page, per_page):
    if page < 1 or per_page < 1:
        raise ValueError("page and per_page must be at least 1")
    start = (page - 1) * per_page
    total_pages = -(-len(items) // per_page)  # ceiling division
    return {"items": items[start:start + per_page], "page": page, "total_pages": total_pages}
"""


def _paginate_matches(fn: Callable[..., Any]) -> bool:
    rng = random.Random(26)
    for _ in range(2000):
        items = list(range(rng.randint(0, 30)))
        per_page, page = rng.randint(1, 8), rng.randint(1, 8)
        expected_pages = math.ceil(len(items) / per_page)
        expected = items[(page - 1) * per_page : page * per_page]
        result = fn(items, page, per_page)
        if result != {"items": expected, "page": page, "total_pages": expected_pages}:
            return False
    return True


def check_paginate(code: str) -> list[str]:
    fn = load_function(code, "paginate")
    ten = list(range(10))
    return run_checks(
        {
            "page 1 is the first page": lambda: fn(ten, 1, 4)["items"] == [0, 1, 2, 3],
            "total_pages rounds up and the last page is partial": lambda: fn(ten, 3, 4)
            == {"items": [8, 9], "page": 3, "total_pages": 3},
            "empty list has 0 pages": lambda: fn([], 1, 5)
            == {"items": [], "page": 1, "total_pages": 0},
            "page < 1 raises ValueError": lambda: raises(ValueError, lambda: fn(ten, 0, 4)),
            "per_page < 1 raises ValueError": lambda: raises(ValueError, lambda: fn(ten, 1, 0)),
            "matches slicing on random inputs": lambda: _paginate_matches(fn),
        }
    )


def verify_paginate() -> None:
    buggy = load_function(PAGINATE_BUGGY, "paginate")
    trace = {"items": [4, 5, 6, 7], "page": 1, "total_pages": 2}
    assert buggy(list(range(10)), 1, 4) == trace
    assert check_paginate(PAGINATE_FIXED) == []
    assert len(check_paginate(PAGINATE_BUGGY)) >= 4


def py_paginate() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="py_11",
            domain="python_debugging",
            prompt_text=(
                "Users of our admin panel say the first page of search results is missing, "
                "and that the last few results never appear.\n\n"
                "Spec: `paginate(items, page, per_page)` uses 1-based pages and returns "
                "`{\"items\": ..., \"page\": page, \"total_pages\": ...}`. `total_pages` is the "
                "number of pages needed to show every item (0 for an empty list). A page "
                "beyond the last returns an empty `items` list. `page < 1` or `per_page < 1` "
                "raises `ValueError`.\n\n"
                + python_block(PAGINATE_BUGGY)
                + "\n\n1. Find every way the code violates the spec, and give a corrected "
                "function.\n"
                "2. What exactly does the buggy `paginate(list(range(10)), 1, 4)` return?"
            ),
            reference_solution=(
                "Bugs:\n\n"
                "1. `start = page * per_page` treats pages as 0-based, so page 1 shows the "
                "second page and the first page is unreachable. Use `(page - 1) * per_page`.\n"
                "2. `len(items) // per_page` rounds down, so a partial last page is never "
                "counted. Use ceiling division.\n"
                "3. Invalid `page` or `per_page` isn't rejected (`per_page = 0` even raises "
                "`ZeroDivisionError`).\n\n"
                + python_block(PAGINATE_FIXED)
                + "\n\nChecks: `paginate(list(range(10)), 1, 4)` gives items [0, 1, 2, 3]; "
                "page 3 gives [8, 9] with total_pages 3; `paginate([], 1, 5)` gives "
                "total_pages 0.\n\n"
                "2. The buggy call returns `{\"items\": [4, 5, 6, 7], \"page\": 1, "
                "\"total_pages\": 2}`."
            ),
            rubric=rubric(
                (
                    "Pages are 1-based: paginate(list(range(10)), 1, 4)[\"items\"] is "
                    "[0, 1, 2, 3].",
                    True,
                ),
                (
                    "total_pages rounds up: 10 items with per_page=4 gives 3, and page 3's "
                    "items are [8, 9].",
                    True,
                ),
                ("An empty list gives total_pages 0, and page 1 returns no items.", False),
                ("page < 1 or per_page < 1 raises ValueError.", False),
                (
                    "States that the buggy call returns items [4, 5, 6, 7] and total_pages 2.",
                    False,
                ),
            ),
        ),
        verify_paginate,
        PythonCheck(
            needles=("def paginate",),
            run=check_paginate,
            trace=(
                (
                    "states the buggy call returns items [4, 5, 6, 7]",
                    r"\[\s*4\s*,\s*5\s*,\s*6\s*,\s*7\s*\]",
                ),
            ),
        ),
    )


RANK_BUGGY = """\
def rank_users(users):
    return sorted(users, key=lambda u: (u["score"], u["name"]), reverse=True)
"""

RANK_FIXED = """\
def rank_users(users):
    return sorted(
        users,
        key=lambda u: (
            u["score"] is None,       # scored users first
            -(u["score"] or 0),       # higher scores first
            u["name"].casefold(),     # then names A to Z, ignoring case
        ),
    )
"""

RANK_TRACE_INPUT: list[dict[str, Any]] = [
    {"name": "bo", "score": 5},
    {"name": "Al", "score": 5},
    {"name": "cy", "score": None},
]


def _rank_compare(a: dict[str, Any], b: dict[str, Any]) -> int:
    if (a["score"] is None) != (b["score"] is None):
        return 1 if a["score"] is None else -1
    if a["score"] is not None and a["score"] != b["score"]:
        return -1 if a["score"] > b["score"] else 1
    x: str = a["name"].casefold()
    y: str = b["name"].casefold()
    return int(x > y) - int(x < y)


def _rank_matches(fn: Callable[..., Any]) -> bool:
    rng = random.Random(27)
    names = ["al", "Al", "bo", "Cy", "cy", "Dee", "eve", "Fay"]
    for _ in range(1500):
        chosen = rng.sample(names, rng.randint(0, len(names)))
        users = [{"name": n, "score": rng.choice([None, 0, 1, 2, 3, 5, 9])} for n in chosen]
        got = [u["name"] for u in fn([dict(u) for u in users])]
        expected = [u["name"] for u in sorted(users, key=functools.cmp_to_key(_rank_compare))]
        if got != expected:
            return False
    return True


def check_rank_users(code: str) -> list[str]:
    fn = load_function(code, "rank_users")

    def names(users: list[dict[str, Any]]) -> list[str]:
        return [u["name"] for u in fn(users)]

    return run_checks(
        {
            "ties are ordered by name A to Z": lambda: names(
                [{"name": "bo", "score": 5}, {"name": "Al", "score": 5}]
            )
            == ["Al", "bo"],
            "None scores come last instead of raising": lambda: names(RANK_TRACE_INPUT)
            == ["Al", "bo", "cy"],
            "names compare case-insensitively": lambda: names(
                [{"name": "Cy", "score": 1}, {"name": "bo", "score": 1}, {"name": "Al", "score": 1}]
            )
            == ["Al", "bo", "Cy"],
            "higher scores come first": lambda: [u["score"] for u in fn(
                [{"name": "a", "score": 3}, {"name": "b", "score": 9}, {"name": "c", "score": 5}]
            )]
            == [9, 5, 3],
            "matches a reference ordering on random users": lambda: _rank_matches(fn),
        }
    )


def verify_rank_users() -> None:
    buggy = load_function(RANK_BUGGY, "rank_users")
    assert raises(TypeError, lambda: buggy(RANK_TRACE_INPUT)), "trace: TypeError"
    assert check_rank_users(RANK_FIXED) == []
    assert len(check_rank_users(RANK_BUGGY)) >= 3


def py_rank_users() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="py_12",
            domain="python_debugging",
            prompt_text=(
                "Our leaderboard lists tied players in reverse alphabetical order, and it "
                "crashed the day we added players who haven't played yet.\n\n"
                "Spec: `rank_users(users)` returns the users (dicts with `name` and `score`) "
                "ordered by score, highest first; equal scores are ordered by name A to Z, "
                "ignoring case; users whose score is `None` come after everyone else, also "
                "ordered by name.\n\n"
                + python_block(RANK_BUGGY)
                + "\n\n1. Find every way the code violates the spec, and give a corrected "
                "function.\n"
                "2. What happens when the buggy version is called with "
                f"`{RANK_TRACE_INPUT}`?"
            ),
            reference_solution=(
                "Bugs:\n\n"
                "1. `reverse=True` reverses the whole key, so tied names come out Z to A.\n"
                "2. A `None` score is compared with integers, which raises `TypeError` in "
                "Python 3.\n"
                "3. Names are compared case-sensitively (`\"Cy\" < \"bo\"`).\n\n"
                "Build an ascending key with a flag for missing scores and a negated score:\n\n"
                + python_block(RANK_FIXED)
                + "\n\nChecks: the example gives Al, bo, cy; tied users \"Cy\", \"bo\", \"Al\" "
                "come out Al, bo, Cy; scores 3, 9, 5 come out 9, 5, 3.\n\n"
                "2. The buggy version raises `TypeError` (`'<' not supported between "
                "instances of 'NoneType' and 'int'`)."
            ),
            rubric=rubric(
                (
                    "Users with the same score are ordered by name A to Z, not reversed: two "
                    "users with score 5 named \"bo\" and \"Al\" come out Al, bo.",
                    True,
                ),
                (
                    "Users whose score is None come last (ordered by name) instead of "
                    "raising TypeError.",
                    True,
                ),
                ("Name ordering is case-insensitive (\"Al\", \"bo\", \"Cy\").", False),
                ("Higher scores come first: scores 3, 9, 5 come out 9, 5, 3.", False),
                ("States that the buggy version raises TypeError for the example.", False),
            ),
        ),
        verify_rank_users,
        PythonCheck(
            needles=("def rank_users",),
            run=check_rank_users,
            trace=(("states the buggy version raises TypeError", r"TypeError"),),
        ),
    )


# ===========================================================================
# STEM / engineering math (every quoted number is computed here)
# ===========================================================================


def _draws() -> tuple[Fraction, Fraction]:
    p_two_red = Fraction(comb(5, 2) * comb(3, 1), comb(8, 3))
    expected_red = Fraction(3 * 5, 8)
    return p_two_red, expected_red


def verify_draws() -> None:
    p, e = _draws()
    balls = ["r"] * 5 + ["b"] * 3
    draws = list(combinations(range(8), 3))
    reds = [sum(balls[i] == "r" for i in d) for d in draws]
    assert p == Fraction(sum(r == 2 for r in reds), len(draws)) == Fraction(15, 28)
    assert e == Fraction(sum(reds), len(draws)) == Fraction(15, 8)
    binomial = 3 * Fraction(5, 8) ** 2 * Fraction(3, 8)
    assert f"{float(binomial):.3f}" == "0.439" and f"{float(p):.3f}" == "0.536"


def math_draws() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="math_04",
            domain="stem_math",
            prompt_text=(
                "A box holds 5 red and 3 blue balls. You draw 3 balls at random without "
                "replacement.\n\n"
                "(a) What is the probability that exactly 2 of them are red?\n"
                "(b) What is the expected number of red balls drawn?\n\n"
                "Give exact fractions."
            ),
            reference_solution=(
                "Draws without replacement follow the hypergeometric distribution. There "
                "are C(8, 3) = 56 equally likely draws.\n\n"
                "(a) C(5, 2) · C(3, 1) / C(8, 3) = 10 · 3 / 56 = **15/28** (≈ 0.536). Using "
                "the binomial 3 · (5/8)² · (3/8) ≈ 0.439 would wrongly assume replacement.\n\n"
                "(b) By linearity, each draw is red with probability 5/8, so the expected "
                "number is 3 · 5/8 = **15/8** (= 1.875)."
            ),
            rubric=rubric(
                (
                    "Uses the hypergeometric distribution (counting combinations without "
                    "replacement).",
                    False,
                ),
                ("Counts C(8, 3) = 56 possible draws.", False),
                ("The answer to (a) is 15/28 (≈ 0.536).", True),
                ("The answer to (b) is 15/8 (= 1.875).", True),
                (
                    "Does not use the with-replacement binomial probability "
                    "3 · (5/8)² · (3/8) ≈ 0.439 as the answer to (a).",
                    False,
                ),
            ),
        ),
        verify_draws,
        MathCheck((("P(2 red) = 15/28", "15/28|0.536"), ("E[red] = 15/8", "15/8|1.875"))),
    )


EMF, INTERNAL_R, R1, R2 = 12.0, 0.5, 6.0, 3.0


def _circuit() -> tuple[float, float, float, float]:
    parallel = R1 * R2 / (R1 + R2)
    current = EMF / (parallel + INTERNAL_R)
    terminal = EMF - current * INTERNAL_R
    p_r2 = terminal**2 / R2
    return parallel, current, terminal, p_r2


def verify_circuit() -> None:
    parallel, current, terminal, p_r2 = _circuit()
    assert math.isclose(parallel, 2.0) and math.isclose(current, 4.8)
    assert math.isclose(terminal, 9.6) and math.isclose(p_r2, 30.72)
    # Branch currents add up and power balances: EMF * I = I^2 r + P_R1 + P_R2.
    assert math.isclose(terminal / R1 + terminal / R2, current)
    assert math.isclose(EMF * current, current**2 * INTERNAL_R + terminal**2 / R1 + p_r2)
    assert f"{(EMF / R2) ** 2 * R2:.3g}" == "48", "ignoring internal resistance gives 48 W"


def math_circuit() -> SeedPrompt:
    _, current, terminal, p_r2 = _circuit()
    return SeedPrompt(
        PromptItem(
            id="math_05",
            domain="stem_math",
            prompt_text=(
                "A 12.0 V battery with an internal resistance of 0.500 Ω powers two "
                "resistors connected in parallel: R1 = 6.00 Ω and R2 = 3.00 Ω.\n\n"
                "(a) What current does the battery deliver?\n"
                "(b) What is the battery's terminal voltage?\n"
                "(c) How much power is dissipated in R2?\n\n"
                "Give each answer to 3 significant figures."
            ),
            reference_solution=(
                "Parallel combination: R1·R2 / (R1 + R2) = 18 / 9 = 2.00 Ω. Total "
                "resistance including the internal resistance: 2.00 + 0.500 = 2.50 Ω.\n\n"
                f"(a) I = 12.0 / 2.50 = **{current:.2f} A**.\n\n"
                f"(b) V = 12.0 − {current:.2f} × 0.500 = **{terminal:.2f} V**.\n\n"
                f"(c) P = V² / R2 = {terminal:.2f}² / 3.00 = **{p_r2:.1f} W**. (Ignoring the "
                "internal resistance would give 12² / 3 = 48 W.)"
            ),
            rubric=rubric(
                ("Computes the parallel resistance as 2.00 Ω.", False),
                ("Includes the internal resistance: total resistance 2.50 Ω.", False),
                (f"The battery current is {current:.2f} A.", True),
                (f"The terminal voltage is {terminal:.2f} V.", False),
                (f"The power dissipated in R2 is {p_r2:.1f} W.", True),
            ),
        ),
        verify_circuit,
        MathCheck(
            (
                ("current 4.80 A", "4.80|4.8"),
                ("terminal voltage 9.60 V", "9.60|9.6"),
                ("power in R2 30.7 W", "30.7|30.72"),
            )
        ),
    )


SAMPLE_N, SAMPLE_MEAN, SAMPLE_SD = 25, 10.12, 0.15


def _t_interval() -> tuple[float, float, float, float]:
    from scipy.stats import t

    critical = float(t.ppf(0.975, SAMPLE_N - 1))
    se = SAMPLE_SD / math.sqrt(SAMPLE_N)
    margin = critical * se
    return critical, margin, SAMPLE_MEAN - margin, SAMPLE_MEAN + margin


def verify_t_interval() -> None:
    critical, margin, low, high = _t_interval()
    assert f"{critical:.3f}" == "2.064"
    assert f"{low:.3f}" == "10.058" and f"{high:.3f}" == "10.182"
    assert f"{margin:.3f}" == "0.062"
    z_margin = 1.96 * SAMPLE_SD / 5
    assert (f"{SAMPLE_MEAN - z_margin:.3f}", f"{SAMPLE_MEAN + z_margin:.3f}") == (
        "10.061",
        "10.179",
    ), "the z-interval shortcut gives different bounds"


def math_t_interval() -> SeedPrompt:
    critical, margin, low, high = _t_interval()
    return SeedPrompt(
        PromptItem(
            id="math_06",
            domain="stem_math",
            prompt_text=(
                "A quality engineer measures the diameter of 25 bolts from a production "
                "run. The sample mean is 10.12 mm and the sample standard deviation is "
                "0.15 mm. Assume diameters are normally distributed.\n\n"
                "Construct a 95% confidence interval for the mean diameter of all bolts in "
                "the run. Give both bounds in mm to 3 decimal places."
            ),
            reference_solution=(
                "The population standard deviation is unknown and n is small, so use the "
                "t-distribution with n − 1 = 24 degrees of freedom: "
                f"t₀.₉₇₅,₂₄ ≈ {critical:.3f}.\n\n"
                "Standard error: 0.15 / √25 = 0.030 mm. Margin: "
                f"{critical:.3f} × 0.030 = {margin:.4f} mm.\n\n"
                f"Interval: 10.12 ± {margin:.4f} = **[{low:.3f}, {high:.3f}] mm**. (Using "
                "z = 1.96 would give [10.061, 10.179], which is too narrow.)"
            ),
            rubric=rubric(
                ("Computes the standard error as 0.15 / √25 = 0.030 mm.", False),
                (
                    f"Uses the t-distribution with 24 degrees of freedom (critical value "
                    f"≈ {critical:.3f}), not z = 1.96.",
                    False,
                ),
                (f"The lower bound is {low:.3f} mm.", True),
                (f"The upper bound is {high:.3f} mm.", True),
                (f"The margin of error is about {margin:.3f} mm.", False),
            ),
        ),
        verify_t_interval,
        MathCheck((("lower bound 10.058", "10.058"), ("upper bound 10.182", "10.182"))),
    )


DIE_SIDES = 12


def _die() -> tuple[Fraction, Fraction]:
    p = Fraction(1, DIE_SIDES)
    expected_rolls = 1 / p
    mean_before = Fraction(sum(range(1, DIE_SIDES)), DIE_SIDES - 1)
    expected_sum_before = (expected_rolls - 1) * mean_before
    return expected_rolls, expected_sum_before


def verify_die() -> None:
    rolls, before = _die()
    assert (rolls, before) == (Fraction(12), Fraction(66))
    # Independent check: sum the series E[S] = sum_k P(K = k) * k * mean_before.
    p = 1 / DIE_SIDES
    series = sum((1 - p) ** k * p * k * 6 for k in range(5000))
    assert math.isclose(series, 66, rel_tol=1e-9)
    rng = random.Random(28)
    totals = []
    for _ in range(40000):
        total = 0
        while (roll := rng.randint(1, DIE_SIDES)) != DIE_SIDES:
            total += roll
        totals.append(total)
    assert abs(sum(totals) / len(totals) - 66) < 1.5
    assert (DIE_SIDES - 1) * Fraction(13, 2) == Fraction(143, 2), "trap: 11 × 6.5 = 71.5"


def math_die() -> SeedPrompt:
    rolls, before = _die()
    return SeedPrompt(
        PromptItem(
            id="math_07",
            domain="stem_math",
            prompt_text=(
                "A fair 12-sided die (faces 1 to 12) is rolled repeatedly until it shows a "
                "12.\n\n"
                "(a) What is the expected number of rolls, including the final 12?\n"
                "(b) What is the expected sum of all the rolls *before* the 12 (not "
                "counting the 12 itself)?\n\n"
                "Give exact values."
            ),
            reference_solution=(
                f"(a) The number of rolls is geometric with p = 1/12, so E = 1/p = **{rolls}**.\n\n"
                f"(b) The expected number of rolls before the 12 is {rolls} − 1 = 11. Each of "
                "those rolls is known *not* to be a 12, so it is uniform on 1 to 11 with "
                "mean 6 (not the unconditional mean 6.5). By Wald's identity the expected "
                f"sum is 11 × 6 = **{before}**. Using 6.5 would give 71.5, which is wrong."
            ),
            rubric=rubric(
                (f"The answer to (a) is {rolls} rolls.", True),
                (
                    "Notes that the rolls before the 12 are uniform on 1 to 11, with mean 6.",
                    False,
                ),
                ("Uses 11 as the expected number of rolls before the 12.", False),
                (f"The answer to (b) is {before}.", True),
                (
                    "Does not use the unconditional mean 6.5 for the rolls before the 12 "
                    "(no answer of 71.5).",
                    False,
                ),
            ),
        ),
        verify_die,
        MathCheck((("expected rolls 12", "12"), ("expected sum before 66", "66"))),
    )


PRINCIPAL, APR, YEARS = 250_000, 0.06, 30


def _loan() -> tuple[float, float]:
    r, n = APR / 12, YEARS * 12
    payment = PRINCIPAL * r / (1 - (1 + r) ** -n)
    return payment, payment * n - PRINCIPAL


def verify_loan() -> None:
    payment, interest = _loan()
    # Independent check: simulate the amortization schedule month by month.
    balance, paid_interest = float(PRINCIPAL), 0.0
    for _ in range(YEARS * 12):
        month_interest = balance * APR / 12
        paid_interest += month_interest
        balance += month_interest - payment
    assert abs(balance) < 1e-6 and math.isclose(paid_interest, interest, rel_tol=1e-9)
    assert f"{payment:,.2f}" == "1,498.88" and f"{interest:,.2f}" == "289,595.47"
    assert f"{round(payment, 2) * 360 - PRINCIPAL:,.2f}" == "289,596.80", "rounded-payment trap"


def math_loan() -> SeedPrompt:
    payment, interest = _loan()
    return SeedPrompt(
        PromptItem(
            id="math_08",
            domain="stem_math",
            prompt_text=(
                "A $250,000 mortgage has a fixed 6% annual interest rate, compounded "
                "monthly, and is repaid in equal monthly payments over 30 years.\n\n"
                "(a) What is the monthly payment, to the cent?\n"
                "(b) How much interest is paid over the life of the loan, to the cent? "
                "Compute it from the unrounded payment."
            ),
            reference_solution=(
                "Monthly rate r = 0.06 / 12 = 0.005; number of payments n = 360.\n\n"
                "(a) Payment = P·r / (1 − (1 + r)^−n) = 250,000 × 0.005 / (1 − 1.005^−360) "
                f"= **${payment:,.2f}**.\n\n"
                f"(b) Total paid = 360 × {payment:.6f} = ${payment * 360:,.2f}; interest = "
                f"total − principal = **${interest:,.2f}**. (Multiplying the rounded "
                "payment instead gives $289,596.80.)"
            ),
            rubric=rubric(
                ("Uses a monthly rate of 0.005 (6% / 12).", False),
                ("Uses 360 monthly payments.", False),
                ("Uses the annuity formula P·r / (1 − (1 + r)^−n) or an equivalent.", False),
                (f"The monthly payment is ${payment:,.2f}.", True),
                (f"The total interest is ${interest:,.2f}.", True),
            ),
        ),
        verify_loan,
        MathCheck(
            (
                ("payment $1,498.88", "1498.88"),
                ("interest $289,595.47", "289595.47"),
            )
        ),
    )


ACCEL, ACCEL_TIME, CRUISE_TIME, BRAKE_DISTANCE = 3.0, 8.0, 20.0, 60.0


def _trip() -> tuple[float, float, float, float, float, float]:
    v = ACCEL * ACCEL_TIME
    d1 = 0.5 * ACCEL * ACCEL_TIME**2
    d2 = v * CRUISE_TIME
    brake_time = 2 * BRAKE_DISTANCE / v
    total = d1 + d2 + BRAKE_DISTANCE
    return v, d1, d2, brake_time, total, total / (ACCEL_TIME + CRUISE_TIME + brake_time)


def verify_trip() -> None:
    v, d1, d2, brake_time, total, average = _trip()
    assert (v, d1, d2, brake_time, total) == (24.0, 96.0, 480.0, 5.0, 636.0)
    assert f"{average:.3g}" == "19.3"
    decel = v**2 / (2 * BRAKE_DISTANCE)
    assert math.isclose(decel, 4.8) and math.isclose(v / decel, brake_time)
    # Numerical integration of the speed profile agrees.
    dt, distance, t, speed = 1e-4, 0.0, 0.0, 0.0
    while t < ACCEL_TIME + CRUISE_TIME + brake_time - 1e-12:
        if t < ACCEL_TIME:
            speed = ACCEL * (t + dt / 2)
        elif t < ACCEL_TIME + CRUISE_TIME:
            speed = v
        else:
            speed = v - decel * (t + dt / 2 - ACCEL_TIME - CRUISE_TIME)
        distance += speed * dt
        t += dt
    assert abs(distance - total) < 0.01


def math_trip() -> SeedPrompt:
    v, d1, d2, brake_time, total, average = _trip()
    return SeedPrompt(
        PromptItem(
            id="math_09",
            domain="stem_math",
            prompt_text=(
                "A car starts from rest and accelerates uniformly at 3.0 m/s² for 8.0 s. It "
                "then drives at constant speed for 20.0 s, and finally brakes uniformly to "
                "a stop over 60.0 m.\n\n"
                "(a) What total distance does it cover?\n"
                "(b) What is its average speed for the whole trip?\n\n"
                "Give both answers to 3 significant figures."
            ),
            reference_solution=(
                f"Acceleration: v = 3.0 × 8.0 = {v:.0f} m/s; d₁ = ½ × 3.0 × 8.0² = {d1:.0f} m.\n"
                f"Cruise: d₂ = {v:.0f} × 20.0 = {d2:.0f} m.\n"
                f"Braking: average speed {v / 2:.0f} m/s over 60.0 m takes "
                f"t₃ = 60.0 / {v / 2:.0f} = {brake_time:.1f} s (deceleration 4.8 m/s²).\n\n"
                f"(a) Total distance = {d1:.0f} + {d2:.0f} + 60 = **{total:.0f} m**.\n\n"
                f"(b) Total time = 8.0 + 20.0 + {brake_time:.1f} = "
                f"{ACCEL_TIME + CRUISE_TIME + brake_time:.0f} s, so the average speed is "
                f"{total:.0f} / {ACCEL_TIME + CRUISE_TIME + brake_time:.0f} = "
                f"**{average:.1f} m/s**. (Averaging the phase speeds would be wrong.)"
            ),
            rubric=rubric(
                (f"Finds the cruising speed {v:.0f} m/s and the first-phase distance 96 m.", False),
                (f"Finds the cruising distance {d2:.0f} m.", False),
                (
                    f"Finds the braking time {brake_time:.1f} s (deceleration 4.8 m/s²).",
                    False,
                ),
                (f"The total distance is {total:.0f} m.", True),
                (f"The average speed is {average:.1f} m/s.", True),
            ),
        ),
        verify_trip,
        MathCheck((("total distance 636 m", "636"), ("average speed 19.3 m/s", "19.3"))),
    )


# ===========================================================================
# SQL (verified in SQLite; the queries use syntax PostgreSQL also accepts)
# ===========================================================================

SQL4_SCHEMA = """\
CREATE TABLE customers (
    id   INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);
CREATE TABLE orders (
    id          INTEGER PRIMARY KEY,
    customer_id INTEGER REFERENCES customers (id),  -- NULL for guest checkouts
    status      TEXT NOT NULL  -- 'pending', 'shipped' or 'cancelled'
);
"""

SQL4_ROWS: Rows = {
    "customers": [(1, "Ann"), (2, "Ben"), (3, "Cal"), (4, "Dee")],
    "orders": [
        (10, 1, "shipped"),
        (11, 2, "cancelled"),
        (12, 4, "cancelled"),
        (13, 4, "pending"),
        (14, None, "shipped"),  # guest checkout
    ],
}

SQL4_REFERENCE = """\
SELECT c.id, c.name
FROM customers AS c
WHERE NOT EXISTS (
    SELECT 1
    FROM orders AS o
    WHERE o.customer_id = c.id
      AND o.status <> 'cancelled'
)
ORDER BY c.id;
"""

SQL4_TRAPS = {
    "NOT IN with a NULL in the subquery returns nothing": """\
SELECT c.id, c.name FROM customers AS c
WHERE c.id NOT IN (SELECT customer_id FROM orders WHERE status <> 'cancelled')
ORDER BY c.id;
""",
    "anti-join that ignores the status": """\
SELECT c.id, c.name FROM customers AS c
LEFT JOIN orders AS o ON o.customer_id = c.id
WHERE o.id IS NULL
ORDER BY c.id;
""",
    "status filter in WHERE after the outer join": """\
SELECT DISTINCT c.id, c.name FROM customers AS c
LEFT JOIN orders AS o ON o.customer_id = c.id
WHERE o.id IS NULL OR o.status = 'cancelled'
ORDER BY c.id;
""",
}


def _sql4_expected() -> list[tuple[Any, ...]]:
    active = {cid for _, cid, status in SQL4_ROWS["orders"] if status != "cancelled"}
    return [(cid, name) for cid, name in SQL4_ROWS["customers"] if cid not in active]


def sql_never_ordered() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="sql_04",
            domain="sql",
            prompt_text=(
                "Schema (PostgreSQL):\n\n" + sql_block(SQL4_SCHEMA) + "\n\n"
                "Marketing wants to email customers who have never placed an order that "
                "wasn't cancelled. Write one query returning `id` and `name` of every "
                "customer with no non-cancelled orders, including customers with no orders "
                "at all, ordered by `id`.\n\n"
                "Note that guest checkouts are stored with a NULL `customer_id`."
            ),
            reference_solution=(
                "Use an anti-join that ignores cancelled orders. `NOT IN (SELECT "
                "customer_id ...)` is the classic trap: guest orders put a NULL in the "
                "subquery, `x NOT IN (..., NULL)` is never true, and the query returns no "
                "rows. A plain `LEFT JOIN ... WHERE o.id IS NULL` misses customers whose "
                "only orders were cancelled; the status condition must go inside the "
                "anti-join.\n\n" + sql_block(SQL4_REFERENCE)
            ),
            rubric=rubric(
                (
                    "Returns customers with no orders at all and customers whose only orders "
                    "were cancelled.",
                    True,
                ),
                (
                    "Is correct even though orders.customer_id contains NULLs: uses NOT "
                    "EXISTS or an anti-join, or filters NULLs out of a NOT IN subquery.",
                    True,
                ),
                (
                    "Ignores cancelled orders when deciding whether a customer has ordered "
                    "(the status condition is inside the subquery or join condition).",
                    False,
                ),
                ("Returns each qualifying customer once, with columns id and name.", False),
                ("Orders the result by id.", False),
            ),
        ),
        lambda: verify_sql(SQL4_SCHEMA, SQL4_ROWS, SQL4_REFERENCE, _sql4_expected(), SQL4_TRAPS),
        SqlCheck(SQL4_SCHEMA, SQL4_ROWS, _sql4_expected()),
    )


SQL5_SCHEMA = """\
CREATE TABLE transactions (
    id           INTEGER PRIMARY KEY,
    account_id   INTEGER NOT NULL,
    kind         TEXT NOT NULL,  -- 'deposit' or 'withdrawal'
    amount_cents INTEGER NOT NULL CHECK (amount_cents > 0),
    created_at   TIMESTAMP NOT NULL
);
"""

SQL5_ROWS: Rows = {
    "transactions": [
        (1, 1, "deposit", 10000, "2025-05-01 09:00:00"),
        (2, 1, "withdrawal", 3000, "2025-05-02 12:00:00"),
        (3, 1, "deposit", 5000, "2025-05-02 12:00:00"),  # same instant as id 2
        (4, 2, "deposit", 2000, "2025-05-01 10:00:00"),
        (5, 1, "withdrawal", 1500, "2025-05-03 08:00:00"),
        (6, 2, "withdrawal", 500, "2025-05-04 08:00:00"),
    ]
}

SQL5_REFERENCE = """\
SELECT id AS transaction_id,
       account_id,
       created_at,
       SUM(CASE WHEN kind = 'deposit' THEN amount_cents ELSE -amount_cents END) OVER (
           PARTITION BY account_id
           ORDER BY created_at, id
           ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
       ) AS balance_after_cents
FROM transactions
ORDER BY account_id, created_at, id;
"""

SQL5_TRAPS = {
    "default RANGE frame gives same-instant rows the same balance": SQL5_REFERENCE.replace(
        "ORDER BY created_at, id\n           ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW",
        "ORDER BY created_at",
    ),
    "withdrawals added instead of subtracted": SQL5_REFERENCE.replace(
        "CASE WHEN kind = 'deposit' THEN amount_cents ELSE -amount_cents END", "amount_cents"
    ),
    "running total across all accounts": SQL5_REFERENCE.replace(
        "PARTITION BY account_id\n           ", ""
    ),
}


def _sql5_expected() -> list[tuple[Any, ...]]:
    rows = sorted(SQL5_ROWS["transactions"], key=lambda r: (r[1], r[4], r[0]))
    balances: dict[int, int] = {}
    out = []
    for tid, account, kind, cents, at in rows:
        balances[account] = balances.get(account, 0) + (cents if kind == "deposit" else -cents)
        out.append((tid, account, at, balances[account]))
    return out


def sql_running_balance() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="sql_05",
            domain="sql",
            prompt_text=(
                "Schema (PostgreSQL):\n\n" + sql_block(SQL5_SCHEMA) + "\n\n"
                "Write one query that returns every transaction with the account's balance "
                "immediately after it: `transaction_id`, `account_id`, `created_at`, "
                "`balance_after_cents`. Every account starts at 0. Deposits add to the "
                "balance and withdrawals subtract (amounts are always stored as positive "
                "numbers). Transactions are applied in `created_at` order; transactions at "
                "the same instant are applied in `id` order. Order the result by "
                "`account_id`, `created_at`, `id`."
            ),
            reference_solution=(
                "Sign each amount by its kind, then take a running SUM per account. The "
                "frame matters: with only `ORDER BY created_at`, the default frame is "
                "`RANGE ... CURRENT ROW`, which includes every row tied on `created_at`, so "
                "two transactions at the same instant would both show the balance after "
                "both. Order by `created_at, id` and use a `ROWS` frame so each "
                "transaction gets its own balance.\n\n" + sql_block(SQL5_REFERENCE)
            ),
            rubric=rubric(
                (
                    "Withdrawals reduce the balance: amounts are signed by kind (e.g. CASE "
                    "WHEN kind = 'deposit' THEN amount_cents ELSE -amount_cents END).",
                    True,
                ),
                ("Uses a running SUM window partitioned by account_id.", True),
                (
                    "Transactions at the same created_at get successive, distinct balances: "
                    "the window is ordered by created_at and id with a ROWS frame (or "
                    "equivalent); ordering by created_at alone with the default RANGE frame "
                    "fails.",
                    False,
                ),
                ("Returns every transaction exactly once with its own balance.", False),
                ("Orders the result by account_id, created_at, id.", False),
            ),
        ),
        lambda: verify_sql(SQL5_SCHEMA, SQL5_ROWS, SQL5_REFERENCE, _sql5_expected(), SQL5_TRAPS),
        SqlCheck(SQL5_SCHEMA, SQL5_ROWS, _sql5_expected()),
    )


SQL6_SCHEMA = """\
CREATE TABLE products (
    id       INTEGER PRIMARY KEY,
    category TEXT NOT NULL,
    name     TEXT NOT NULL
);
CREATE TABLE sales (
    id         INTEGER PRIMARY KEY,
    product_id INTEGER NOT NULL REFERENCES products (id),
    units      INTEGER NOT NULL
);
"""

SQL6_ROWS: Rows = {
    "products": [
        (1, "tools", "hammer"),
        (2, "tools", "saw"),
        (3, "tools", "drill"),
        (4, "garden", "hose"),
        (5, "garden", "rake"),
        (6, "garden", "shovel"),
    ],
    "sales": [
        (1, 1, 20),
        (2, 1, 30),
        (3, 2, 30),
        (4, 3, 30),  # drill ties with saw; saw has the lower id
        (5, 4, 3),
        (6, 4, 4),
        (7, 5, 4),
        (8, 6, 1),
    ],
}

SQL6_REFERENCE = """\
WITH units AS (
    SELECT p.category, p.id AS product_id, p.name, SUM(s.units) AS units
    FROM products AS p
    JOIN sales AS s ON s.product_id = p.id
    GROUP BY p.category, p.id, p.name
),
ranked AS (
    SELECT category, product_id, name, units,
           ROW_NUMBER() OVER (PARTITION BY category ORDER BY units DESC, product_id) AS rn,
           SUM(units) OVER (PARTITION BY category) AS category_units
    FROM units
)
SELECT category, product_id, name, units,
       ROUND(100.0 * units / category_units, 1) AS pct_of_category
FROM ranked
WHERE rn <= 2
ORDER BY category, rn;
"""

SQL6_TRAPS = {
    "integer division truncates the percentage": SQL6_REFERENCE.replace(
        "ROUND(100.0 * units / category_units, 1)", "ROUND(100 * units / category_units, 1)"
    ),
    "RANK keeps both tied products": SQL6_REFERENCE.replace(
        "ROW_NUMBER() OVER (PARTITION BY category ORDER BY units DESC, product_id)",
        "RANK() OVER (PARTITION BY category ORDER BY units DESC)",
    ),
    "share of the top two instead of the whole category": """\
WITH units AS (
    SELECT p.category, p.id AS product_id, p.name, SUM(s.units) AS units
    FROM products AS p JOIN sales AS s ON s.product_id = p.id
    GROUP BY p.category, p.id, p.name
),
top2 AS (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY category ORDER BY units DESC, product_id) AS rn
    FROM units
)
SELECT category, product_id, name, units,
       ROUND(100.0 * units / SUM(units) OVER (PARTITION BY category), 1)
FROM top2 WHERE rn <= 2
ORDER BY category, rn;
""",
}


def _sql6_expected() -> list[tuple[Any, ...]]:
    units: dict[int, int] = {}
    for _, pid, n in SQL6_ROWS["sales"]:
        units[pid] = units.get(pid, 0) + n
    rows = []
    for category in sorted({c for _, c, _ in SQL6_ROWS["products"]}):
        products = [(pid, name) for pid, c, name in SQL6_ROWS["products"] if c == category]
        total = sum(units.get(pid, 0) for pid, _ in products)
        ranked = sorted((p for p in products if p[0] in units), key=lambda p: (-units[p[0]], p[0]))
        for pid, name in ranked[:2]:
            rows.append((category, pid, name, units[pid], round(100 * units[pid] / total, 1)))
    return rows


def sql_top_sellers() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="sql_06",
            domain="sql",
            prompt_text=(
                "Schema (PostgreSQL):\n\n" + sql_block(SQL6_SCHEMA) + "\n\n"
                "Write one query that returns the two best-selling products in each "
                "category by total units sold: `category`, `product_id`, `name`, `units`, "
                "and `pct_of_category` (the product's share of all units sold in its "
                "category, as a percentage rounded to 1 decimal place).\n\n"
                "- Break ties in units by the lower `product_id`, and return exactly two "
                "rows per category (fewer only if the category has fewer products with "
                "sales).\n"
                "- Order by `category`, then by rank within the category."
            ),
            reference_solution=(
                "Sum units per product first, then rank within each category with "
                "`ROW_NUMBER()` ordered by units and `product_id`, so ties can't produce a "
                "third row (`RANK()` would keep both tied products). Compute the category "
                "total *before* keeping the top two, otherwise the share is out of the top "
                "two only. Multiply by `100.0`: integer division would truncate 45.45 to "
                "45.\n\n" + sql_block(SQL6_REFERENCE)
            ),
            rubric=rubric(
                (
                    "Returns exactly two products per category, breaking the units tie by "
                    "product_id (ROW_NUMBER or equivalent), so 'saw' is listed and 'drill' "
                    "is not.",
                    True,
                ),
                (
                    "Computes the percentage against the category's total units across all "
                    "its products, not just the top two.",
                    True,
                ),
                (
                    "Avoids integer division (e.g. 100.0 * units / total), so hammer shows "
                    "45.5, not 45.",
                    False,
                ),
                ("Sums units over all of a product's sales rows before ranking.", False),
                ("Orders by category, then by rank within the category.", False),
            ),
        ),
        lambda: verify_sql(SQL6_SCHEMA, SQL6_ROWS, SQL6_REFERENCE, _sql6_expected(), SQL6_TRAPS),
        SqlCheck(SQL6_SCHEMA, SQL6_ROWS, _sql6_expected()),
    )


SQL7_SCHEMA = """\
CREATE TABLE orders (
    id           INTEGER PRIMARY KEY,
    order_year   INTEGER NOT NULL,  -- precomputed from the order timestamp
    order_month  INTEGER NOT NULL,  -- 1 to 12
    amount_cents INTEGER NOT NULL
);
"""

SQL7_ROWS: Rows = {
    "orders": [
        (1, 2025, 1, 10000),
        (2, 2025, 1, 5000),
        (3, 2025, 2, 20000),
        (4, 2025, 4, 8000),  # no orders in March
        (5, 2025, 7, 3000),
        (6, 2024, 3, 99999),  # another year
        (7, 2024, 12, 77777),
    ]
}

SQL7_REFERENCE = """\
WITH RECURSIVE months (month) AS (
    SELECT 1
    UNION ALL
    SELECT month + 1 FROM months WHERE month < 12
),
revenue AS (
    SELECT order_month AS month, SUM(amount_cents) AS revenue_cents
    FROM orders
    WHERE order_year = 2025
    GROUP BY order_month
)
SELECT m.month,
       COALESCE(r.revenue_cents, 0) AS revenue_cents,
       COALESCE(r.revenue_cents, 0)
           - LAG(COALESCE(r.revenue_cents, 0)) OVER (ORDER BY m.month) AS change_cents
FROM months AS m
LEFT JOIN revenue AS r ON r.month = m.month
ORDER BY m.month;
"""

SQL7_TRAPS = {
    "only months that have orders": """\
SELECT order_month, SUM(amount_cents),
       SUM(amount_cents) - LAG(SUM(amount_cents)) OVER (ORDER BY order_month)
FROM orders WHERE order_year = 2025
GROUP BY order_month ORDER BY order_month;
""",
    "NULL instead of 0 for empty months": SQL7_REFERENCE.replace(
        "COALESCE(r.revenue_cents, 0) AS revenue_cents,\n"
        "       COALESCE(r.revenue_cents, 0)\n"
        "           - LAG(COALESCE(r.revenue_cents, 0))",
        "r.revenue_cents,\n       r.revenue_cents\n           - LAG(r.revenue_cents)",
    ),
    "all years counted": SQL7_REFERENCE.replace("    WHERE order_year = 2025\n", ""),
}


def _sql7_expected() -> list[tuple[Any, ...]]:
    revenue = dict.fromkeys(range(1, 13), 0)
    for _, year, month, cents in SQL7_ROWS["orders"]:
        if year == 2025:
            revenue[month] += cents
    rows: list[tuple[Any, ...]] = []
    for month in range(1, 13):
        change = None if month == 1 else revenue[month] - revenue[month - 1]
        rows.append((month, revenue[month], change))
    return rows


def sql_monthly_change() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="sql_07",
            domain="sql",
            prompt_text=(
                "Schema (PostgreSQL):\n\n" + sql_block(SQL7_SCHEMA) + "\n\n"
                "Write one query for the 2025 revenue report: one row for **every** month "
                "1 to 12 of 2025 with `month`, `revenue_cents` (0 for months without "
                "orders) and `change_cents` (this month's revenue minus the previous "
                "calendar month's; NULL for January). Order by `month`."
            ),
            reference_solution=(
                "Generate the 12 months (a recursive CTE works in PostgreSQL and SQLite; "
                "`generate_series(1, 12)` is PostgreSQL-only), left-join the 2025 revenue, "
                "and turn missing months into 0 before taking `LAG`. Running `LAG` over "
                "only the months that have orders would compare April with February, "
                "skipping the empty March.\n\n" + sql_block(SQL7_REFERENCE)
            ),
            rubric=rubric(
                (
                    "Returns all 12 months of 2025, including months without orders (a "
                    "generated calendar, e.g. a recursive CTE, generate_series or VALUES, "
                    "left-joined to the revenue).",
                    True,
                ),
                (
                    "Computes the change against the previous calendar month, so April's "
                    "change is measured against March's 0, not against February.",
                    True,
                ),
                ("Months without orders show revenue 0, not NULL.", False),
                ("Counts only 2025 orders.", False),
                ("January's change is NULL, and rows are ordered by month.", False),
            ),
        ),
        lambda: verify_sql(SQL7_SCHEMA, SQL7_ROWS, SQL7_REFERENCE, _sql7_expected(), SQL7_TRAPS),
        SqlCheck(SQL7_SCHEMA, SQL7_ROWS, _sql7_expected()),
    )


SQL8_SCHEMA = """\
CREATE TABLE employees (
    id         INTEGER PRIMARY KEY,
    name       TEXT NOT NULL,
    manager_id INTEGER REFERENCES employees (id),  -- NULL for the CEO
    salary     INTEGER NOT NULL
);
"""

SQL8_ROWS: Rows = {
    "employees": [
        (1, "Ada", None, 300),
        (2, "Ben", 1, 200),
        (3, "Cyd", 2, 250),
        (4, "Dot", 2, 200),  # same salary as her manager
        (5, "Eli", 1, 310),
    ]
}

SQL8_REFERENCE = """\
SELECT e.id AS employee_id,
       e.name AS employee_name,
       m.name AS manager_name,
       CASE WHEN m.id IS NOT NULL AND e.salary > m.salary THEN 1 ELSE 0 END
           AS earns_more_than_manager
FROM employees AS e
LEFT JOIN employees AS m ON m.id = e.manager_id
ORDER BY e.id;
"""

SQL8_TRAPS = {
    "inner join drops the CEO": SQL8_REFERENCE.replace(
        "LEFT JOIN employees AS m", "JOIN employees AS m"
    ),
    "joined to reports instead of the manager": SQL8_REFERENCE.replace(
        "ON m.id = e.manager_id", "ON m.manager_id = e.id"
    ),
    ">= flags equal salaries": SQL8_REFERENCE.replace(
        "e.salary > m.salary", "e.salary >= m.salary"
    ),
}


def _sql8_expected() -> list[tuple[Any, ...]]:
    people = {eid: (name, mgr, salary) for eid, name, mgr, salary in SQL8_ROWS["employees"]}
    rows = []
    for eid, (name, mgr, salary) in sorted(people.items()):
        manager = people.get(mgr) if mgr is not None else None
        flag = 1 if manager is not None and salary > manager[2] else 0
        rows.append((eid, name, manager[0] if manager else None, flag))
    return rows


def sql_manager_pay() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="sql_08",
            domain="sql",
            prompt_text=(
                "Schema (PostgreSQL):\n\n" + sql_block(SQL8_SCHEMA) + "\n\n"
                "Write one query that returns every employee with their manager: "
                "`employee_id`, `employee_name`, `manager_name` (NULL if they have no "
                "manager) and `earns_more_than_manager` (1 if the employee's salary is "
                "strictly greater than their manager's, otherwise 0, including for "
                "employees without a manager). Order by `employee_id`."
            ),
            reference_solution=(
                "Self-join `employees` to itself, matching each employee's `manager_id` to "
                "the manager's `id`. Use a `LEFT JOIN` so the CEO (no manager) is kept with "
                "a NULL manager name, and make the flag 0, not NULL, when there is no "
                "manager. The comparison is strict: equal pay is not \"more\".\n\n"
                + sql_block(SQL8_REFERENCE)
            ),
            rubric=rubric(
                (
                    "Includes employees without a manager (LEFT JOIN), with a NULL "
                    "manager_name.",
                    True,
                ),
                (
                    "Joins each employee to their own manager (manager.id = "
                    "employee.manager_id), not to their reports.",
                    True,
                ),
                (
                    "Flags strictly higher salaries only: an employee paid the same as "
                    "their manager gets 0.",
                    False,
                ),
                ("Employees without a manager get 0, not NULL.", False),
                ("Returns one row per employee, ordered by employee_id.", False),
            ),
        ),
        lambda: verify_sql(SQL8_SCHEMA, SQL8_ROWS, SQL8_REFERENCE, _sql8_expected(), SQL8_TRAPS),
        SqlCheck(SQL8_SCHEMA, SQL8_ROWS, _sql8_expected()),
    )


SQL9_SCHEMA = """\
CREATE TABLE order_events (
    id         INTEGER PRIMARY KEY,
    order_id   INTEGER NOT NULL,
    status     TEXT NOT NULL,  -- created, paid, shipped, refunded, deleted
    created_at TIMESTAMP NOT NULL
);
"""

SQL9_ROWS: Rows = {
    "order_events": [
        (1, 1, "created", "2025-06-01 10:00:00"),
        (2, 1, "paid", "2025-06-01 10:05:00"),
        (3, 1, "shipped", "2025-06-02 09:00:00"),
        (4, 2, "created", "2025-06-01 11:00:00"),
        (5, 2, "paid", "2025-06-01 11:02:00"),
        (6, 3, "created", "2025-06-01 12:00:00"),
        (7, 3, "paid", "2025-06-01 12:01:00"),
        (8, 3, "deleted", "2025-06-03 08:00:00"),
        (9, 4, "created", "2025-06-01 13:00:00"),
        (10, 4, "paid", "2025-06-01 13:30:00"),
        (11, 4, "refunded", "2025-06-01 13:30:00"),  # same instant, higher id
        (12, 5, "created", "2025-06-02 14:00:00"),
        (13, 6, "created", "2025-06-02 15:00:00"),
        (14, 6, "shipped", "2025-06-03 15:00:00"),
    ]
}

SQL9_REFERENCE = """\
WITH latest AS (
    SELECT order_id,
           status,
           ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY created_at DESC, id DESC) AS rn
    FROM order_events
)
SELECT status, COUNT(*) AS order_count
FROM latest
WHERE rn = 1
  AND status <> 'deleted'
GROUP BY status
ORDER BY order_count DESC, status;
"""

SQL9_TRAPS = {
    "deleted events filtered out before picking the latest": """\
WITH latest AS (
    SELECT order_id, status,
           ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY created_at DESC, id DESC) AS rn
    FROM order_events
    WHERE status <> 'deleted'
)
SELECT status, COUNT(*) FROM latest WHERE rn = 1
GROUP BY status ORDER BY COUNT(*) DESC, status;
""",
    "join on MAX(created_at) double-counts ties": """\
SELECT e.status, COUNT(*) AS order_count
FROM order_events AS e
JOIN (SELECT order_id, MAX(created_at) AS at FROM order_events GROUP BY order_id) AS m
  ON m.order_id = e.order_id AND m.at = e.created_at
WHERE e.status <> 'deleted'
GROUP BY e.status ORDER BY order_count DESC, e.status;
""",
    "MAX(status) picks the alphabetically last status": """\
SELECT status, COUNT(*) AS order_count
FROM (SELECT order_id, MAX(status) AS status FROM order_events GROUP BY order_id) AS t
WHERE status <> 'deleted'
GROUP BY status ORDER BY order_count DESC, status;
""",
}


def _sql9_expected() -> list[tuple[Any, ...]]:
    latest: dict[int, tuple[str, int, str]] = {}
    for eid, order_id, status, at in SQL9_ROWS["order_events"]:
        if order_id not in latest or (at, eid) > (latest[order_id][0], latest[order_id][1]):
            latest[order_id] = (at, eid, status)
    counts: dict[str, int] = {}
    for _, _, status in latest.values():
        if status != "deleted":
            counts[status] = counts.get(status, 0) + 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


def sql_latest_status() -> SeedPrompt:
    return SeedPrompt(
        PromptItem(
            id="sql_09",
            domain="sql",
            prompt_text=(
                "Schema (PostgreSQL):\n\n" + sql_block(SQL9_SCHEMA) + "\n\n"
                "Each order's current status is its latest event by `created_at`; when two "
                "events share a `created_at`, the one with the higher `id` is later. "
                "Orders whose current status is `'deleted'` must be left out entirely.\n\n"
                "Write one query that counts orders by current status: `status`, "
                "`order_count`, ordered by `order_count` descending, then `status`."
            ),
            reference_solution=(
                "Pick each order's latest event with `ROW_NUMBER()` ordered by `created_at "
                "DESC, id DESC` (so ties resolve to one event), and only then drop orders "
                "whose latest status is 'deleted'. Filtering 'deleted' events out *first* "
                "would count a deleted order under its previous status. Joining on "
                "`MAX(created_at)` double-counts orders with two events at the same "
                "instant, and `MAX(status)` picks the alphabetically last status, not the "
                "latest one.\n\n" + sql_block(SQL9_REFERENCE)
            ),
            rubric=rubric(
                (
                    "Picks each order's latest event by created_at, with ties broken by the "
                    "higher event id (e.g. ROW_NUMBER() ... ORDER BY created_at DESC, id "
                    "DESC).",
                    True,
                ),
                (
                    "Excludes orders whose latest status is 'deleted' after picking the "
                    "latest event, rather than filtering 'deleted' events out first.",
                    True,
                ),
                (
                    "Counts each order exactly once (no duplicates when two events share a "
                    "timestamp).",
                    False,
                ),
                (
                    "Returns status and order_count, ordered by order_count descending, "
                    "then status.",
                    False,
                ),
                (
                    "Does not use MAX(status) or another aggregate over the status text to "
                    "pick the latest status.",
                    False,
                ),
            ),
        ),
        lambda: verify_sql(SQL9_SCHEMA, SQL9_ROWS, SQL9_REFERENCE, _sql9_expected(), SQL9_TRAPS),
        SqlCheck(SQL9_SCHEMA, SQL9_ROWS, _sql9_expected()),
    )


def build_more_prompts() -> list[SeedPrompt]:
    return [
        py_chunked(),
        py_deep_merge(),
        py_token_bucket(),
        py_parse_config(),
        py_min_coins(),
        py_minutes_between(),
        py_paginate(),
        py_rank_users(),
        math_draws(),
        math_circuit(),
        math_t_interval(),
        math_die(),
        math_loan(),
        math_trip(),
        sql_never_ordered(),
        sql_running_balance(),
        sql_top_sellers(),
        sql_monthly_change(),
        sql_manager_pay(),
        sql_latest_status(),
    ]
