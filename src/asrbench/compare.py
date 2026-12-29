"""Compare saved runs on the same clips, with bootstrap intervals.

Clips are the resampling unit: words inside one clip share a speaker, a
microphone and a topic, so resampling words would make the interval too
narrow. For a pair of systems the *same* resampled clips are used for both,
which is what makes the difference interval a paired one.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .report import ResultsError, UtteranceResult

RESAMPLES = 10_000


@dataclass(frozen=True)
class Interval:
    value: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.value:.3f} [{self.low:.3f}, {self.high:.3f}]"


def _wer(items: list[UtteranceResult]) -> float:
    words = sum(item.ref_words for item in items)
    return sum(item.word_edits for item in items) / words if words else 0.0


def _cer(items: list[UtteranceResult]) -> float:
    chars = sum(item.ref_chars for item in items)
    return sum(item.char_edits for item in items) / chars if chars else 0.0


def _interval(value: float, draws: list[float]) -> Interval:
    ordered = sorted(draws)
    last = len(ordered) - 1
    return Interval(value, ordered[round(0.025 * last)], ordered[round(0.975 * last)])


def align(
    first: list[UtteranceResult], second: list[UtteranceResult]
) -> tuple[list[UtteranceResult], list[UtteranceResult]]:
    """Order both runs by clip id; refuse runs that scored different clips."""
    left = {item.utt_id: item for item in first}
    right = {item.utt_id: item for item in second}
    if left.keys() != right.keys():
        odd = sorted(left.keys() ^ right.keys())
        raise ResultsError(f"the runs cover different clips: {', '.join(odd[:5])}")
    keys = sorted(left)
    for key in keys:
        if left[key].reference != right[key].reference:
            raise ResultsError(f"the runs used different references for {key}")
    return [left[key] for key in keys], [right[key] for key in keys]


def compare(
    first: list[UtteranceResult],
    second: list[UtteranceResult],
    *,
    resamples: int = RESAMPLES,
    seed: int = 13,
) -> dict[str, Interval]:
    """WER of both runs and of ``second - first``, each with a 95% interval."""
    first, second = align(first, second)
    rng = random.Random(seed)
    size = len(first)
    draws_first, draws_second, draws_gap = [], [], []
    for _ in range(resamples):
        picks = [rng.randrange(size) for _ in range(size)]
        a = _wer([first[i] for i in picks])
        b = _wer([second[i] for i in picks])
        draws_first.append(a)
        draws_second.append(b)
        draws_gap.append(b - a)
    a, b = _wer(first), _wer(second)
    return {
        "first": _interval(a, draws_first),
        "second": _interval(b, draws_second),
        "gap": _interval(b - a, draws_gap),
    }


def render_comparison(
    first: list[UtteranceResult],
    second: list[UtteranceResult],
    *,
    resamples: int = RESAMPLES,
    seed: int = 13,
) -> str:
    """Markdown table: one row per language plus an overall row."""
    if not first or not second:
        raise ResultsError("cannot compare an empty run")
    first, second = align(first, second)
    a_name, b_name = first[0].provider, second[0].provider
    lines = [
        f"## {b_name} compared with {a_name}",
        "",
        f"| Language | Clips | Words | {a_name} WER | {b_name} WER | "
        f"WER gap ({b_name} - {a_name}) | {a_name} CER | {b_name} CER |",
        "| --- | ---: | ---: | --- | --- | --- | ---: | ---: |",
    ]
    for language in [*sorted({item.language for item in first}), "all"]:
        a = [x for x in first if language in (x.language, "all")]
        b = [x for x in second if language in (x.language, "all")]
        stats = compare(a, b, resamples=resamples, seed=seed)
        words = sum(item.ref_words for item in a)
        lines.append(
            f"| {language} | {len(a)} | {words} | {stats['first']} | "
            f"{stats['second']} | {stats['gap']} | {_cer(a):.3f} | {_cer(b):.3f} |"
        )
    lines += [
        "",
        f"Brackets are 95% percentile bootstrap intervals over clips "
        f"({resamples:,} resamples, seed {seed}).",
    ]
    return "\n".join(lines) + "\n"
