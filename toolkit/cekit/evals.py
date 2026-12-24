"""Run a test set, score it, and put an interval on a pass rate.

No language-model logic lives here: `fn` is any Python callable. Every test
set has a development part (read it, tune on it) and a test part (only score
it); a count on a slide is always from the test part.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
PARTS = ("development", "test")
Z_95 = 1.959963984540054  # normal quantile for a two-sided 95 percent interval


@dataclass
class CaseResult:
    """One run of one case.

    seconds is the wall time of the call. tokens_in, tokens_out, and cost_usd
    are read from the output when it has attributes of those names (the Reply
    of cekit.llm), and are None otherwise. error is None, or the exception as
    'TypeName: message'; the exception object itself is kept in `exception`.
    passed is None until a scorer sets it.
    """

    case_id: str
    repeat: int
    output: Any
    seconds: float
    tokens_in: int | None = None
    tokens_out: int | None = None
    cost_usd: float | None = None
    error: str | None = None
    exception: BaseException | None = None
    passed: bool | None = None

    def as_dict(self) -> dict:
        """Plain data; the exception object is left out and the output is kept as it is."""
        data = {k: v for k, v in asdict(self).items() if k not in ("exception", "output")}
        data["output"] = self.output
        return data


def _one_run(fn: Callable, argument: Any, case_id: str, repeat: int) -> CaseResult:
    start = time.perf_counter()
    try:
        output, exception = fn(argument), None
    except Exception as caught:  # a failed run is a result, not a crash of the test set
        output, exception = None, caught
    seconds = time.perf_counter() - start
    return CaseResult(
        case_id=case_id, repeat=repeat, output=output, seconds=seconds,
        tokens_in=getattr(output, "tokens_in", None),
        tokens_out=getattr(output, "tokens_out", None),
        cost_usd=getattr(output, "cost_usd", None),
        error=None if exception is None else f"{type(exception).__name__}: {exception}",
        exception=exception,
    )


def run_cases(
    fn: Callable[[Any], Any], cases: Iterable[Any], repeats: int = 1, input_key: str | None = None
) -> list[CaseResult]:
    """Call fn on every case, `repeats` times each, and record every run.

    A case is usually a dictionary with an 'id'. fn receives the whole case,
    or case[input_key] when input_key is given (so that fn cannot see the
    truth). An exception inside fn is stored in the result and the run goes on.
    """
    results: list[CaseResult] = []
    for index, case in enumerate(cases):
        case_id = str(case.get("id", index)) if isinstance(case, dict) else str(index)
        argument = case[input_key] if input_key is not None else case
        for repeat in range(repeats):
            results.append(_one_run(fn, argument, case_id, repeat))
    return results


def _same(expected: Any, got: Any, tolerance: float) -> bool:
    """Numbers within a relative tolerance; text without case and outer spaces; lists item by item."""
    if isinstance(expected, bool) or isinstance(got, bool) or expected is None or got is None:
        return expected is got
    if isinstance(expected, (int, float)) and isinstance(got, (int, float)):
        return math.isclose(got, expected, rel_tol=tolerance, abs_tol=1e-12)
    if isinstance(expected, str) and isinstance(got, str):
        return expected.strip().casefold() == got.strip().casefold()
    if isinstance(expected, (list, tuple)) and isinstance(got, (list, tuple)):
        return len(expected) == len(got) and all(_same(e, g, tolerance) for e, g in zip(expected, got))
    if isinstance(expected, dict) and isinstance(got, dict):
        return expected.keys() == got.keys() and all(_same(v, got[k], tolerance) for k, v in expected.items())
    return expected == got


def score_fields(expected: dict, got: dict, tolerance: float = 0.01) -> dict[str, bool]:
    """Compare got with expected, one entry per field of expected.

    Numbers agree within the relative tolerance (0.01 is 1 percent). Text is
    compared without case and outer spaces. A missing field is False. Fields
    of got that expected does not have are ignored.
    """
    return {
        key: key in got and _same(value, got[key], tolerance)
        for key, value in expected.items()
    }


def pass_rate_interval(passed: int, total: int) -> tuple[float, float]:
    """The Wilson 95 percent interval for a pass rate, as two fractions from 0 to 1.

    Example: 20 of 20 gives (0.839, 1.0): with 20 passes in 20 runs the true
    rate may still be as low as 84 percent.
    """
    if total <= 0 or not 0 <= passed <= total:
        raise ValueError(f"Need 0 <= passed <= total and total > 0; got {passed} of {total}.")
    p = passed / total
    z2 = Z_95**2
    center = (p + z2 / (2 * total)) / (1 + z2 / total)
    half = Z_95 * math.sqrt(p * (1 - p) / total + z2 / (4 * total**2)) / (1 + z2 / total)
    return max(0.0, center - half), min(1.0, center + half)


def _total(values: list) -> float | None:
    known = [v for v in values if v is not None]
    return sum(known) if known else None


def _summary_row(case_id: str, runs: list[CaseResult]) -> dict:
    scored = [r for r in runs if r.passed is not None]
    return {
        "case_id": case_id,
        "runs": len(runs),
        "errors": sum(r.error is not None for r in runs),
        "passed": sum(bool(r.passed) for r in scored) if scored else None,
        "seconds_mean": sum(r.seconds for r in runs) / len(runs),
        "tokens_in": _total([r.tokens_in for r in runs]),
        "tokens_out": _total([r.tokens_out for r in runs]),
        "cost_usd": _total([r.cost_usd for r in runs]),
    }


def _markdown(table: pd.DataFrame) -> str:
    def cell(value: Any) -> str:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return ""
        return f"{value:.4g}" if isinstance(value, float) else str(value)

    lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    for row in table.itertuples(index=False):
        lines.append("| " + " | ".join(cell(v) for v in row) + " |")
    return "\n".join(lines)


def summary_table(results: list[CaseResult], as_markdown: bool = False) -> pd.DataFrame | str:
    """One row per case: runs, errors, passes, mean seconds, total tokens and cost.

    `passed` counts the runs whose `passed` flag a scorer set to True; it is
    empty when nothing was scored. With as_markdown=True the table is returned
    as Markdown text.
    """
    by_case: dict[str, list[CaseResult]] = {}
    for result in results:
        by_case.setdefault(result.case_id, []).append(result)
    table = pd.DataFrame(
        [_summary_row(case_id, runs) for case_id, runs in by_case.items()],
        columns=["case_id", "runs", "errors", "passed", "seconds_mean",
                 "tokens_in", "tokens_out", "cost_usd"],
    ).astype(object).where(lambda frame: frame.notna(), None)
    return _markdown(table) if as_markdown else table


def load_cases(name: str, part: str = "test", data_dir: str | Path | None = None) -> list[dict]:
    """Read one part of a test set from cekit/data (or from data_dir).

    name: the file name with or without '.json', for example 'beam_requests_30'.
    part: 'test' (the default; only score it) or 'development' (read it, tune on it).
    The file holds {"id": ..., "description": ..., "development": [...], "test": [...]}.
    """
    if part not in PARTS:
        raise ValueError(f"part must be one of {PARTS}; got {part!r}.")
    folder = Path(data_dir) if data_dir is not None else DATA_DIR
    path = folder / (name if name.endswith(".json") else f"{name}.json")
    if not path.exists():
        found = sorted(p.stem for p in folder.glob("*.json"))
        raise FileNotFoundError(f"No test set {path.name!r} in {folder}. Found: {found}.")
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if part not in data:
        raise KeyError(f"{path.name} has no {part!r} part; every test set needs both {PARTS}.")
    return list(data[part])
