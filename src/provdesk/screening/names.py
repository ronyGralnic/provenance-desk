"""Name normalisation and fuzzy matching for sanctions screening.

Screening fails in two directions. A false negative ("Vanadiy-Oka" written in
Cyrillic) lets a sanctioned supplier through; a false positive ("Oka Valley
Foods") buries analysts in noise until they stop reading alerts. So we:

1. normalise: Unicode NFKD, strip accents, transliterate Cyrillic, drop legal
   forms (PJSC, LLC, a.s., GmbH...), which carry no identity;
2. score with several RapidFuzz scorers and keep the best;
3. adjust by country: same country is mild evidence for, a different known
   country is mild evidence against (companies rarely change jurisdiction).

The thresholds are not guessed: `evals/run_evals.py screening` sweeps them on a
labelled set and reports precision/recall per threshold.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from rapidfuzz import fuzz

CYRILLIC = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e", "ж": "zh", "з": "z",
    "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
    "с": "s", "т": "t", "у": "u", "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh",
    "щ": "shch", "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}  # fmt: skip
LEGAL_FORMS = frozenset(
    [
        "pjsc",
        "jsc",
        "ojsc",
        "pao",
        "oao",
        "ooo",
        "zao",
        "llc",
        "ltd",
        "limited",
        "plc",
        "ag",
        "gmbh",
        "sa",
        "s",
        "a",
        "as",
        "a",
        "s",
        "sro",
        "s",
        "r",
        "o",
        "inc",
        "corp",
        "corporation",
        "co",
        "company",
        "llp",
        "bv",
        "nv",
        "spa",
        "srl",
        "kg",
        "fze",
        "fzco",
        "pty",
        "sas",
        "oy",
        "ab",
    ]
)
GENERIC = frozenset(
    ["group", "holding", "holdings", "international", "trading", "the", "and", "of"]
)


def transliterate(text: str) -> str:
    return "".join(CYRILLIC.get(ch, ch) for ch in text.lower())


def normalize(name: str) -> str:
    text = transliterate(name)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^a-z0-9]+", " ", text)
    tokens = [t for t in text.split() if t not in LEGAL_FORMS]
    return " ".join(tokens)


def core(name: str) -> str:
    """Normalised name without generic words: 'Ferrum Group SA' -> 'ferrum'."""
    tokens = [t for t in normalize(name).split() if t not in GENERIC]
    return " ".join(tokens) or normalize(name)


@dataclass(frozen=True)
class MatchScore:
    score: float
    matched_name: str
    features: dict[str, float]


def name_similarity(a: str, b: str) -> dict[str, float]:
    na, nb = normalize(a), normalize(b)
    ca, cb = core(a), core(b)
    return {
        "ratio": fuzz.ratio(na, nb) / 100,
        "token_sort": fuzz.token_sort_ratio(na, nb) / 100,
        # token_set on the *core* names: "Ferrum Holdings Plc" vs "Ferrum Plc" -> 1.0
        "core_token_set": fuzz.token_set_ratio(ca, cb) / 100 if ca and cb else 0.0,
        # Penalise when one side has many extra distinctive tokens ("Oka Valley Foods").
        "core_len_ratio": min(len(ca), len(cb)) / max(len(ca), len(cb), 1),
    }


def score_names(
    query: str,
    candidates: list[str],
    query_country: str | None = None,
    candidate_country: str | None = None,
) -> MatchScore:
    best = MatchScore(0.0, "", {})
    for candidate in candidates:
        f = name_similarity(query, candidate)
        subset = f["core_token_set"] * (0.6 + 0.4 * f["core_len_ratio"])
        base = max(f["ratio"], f["token_sort"], subset)
        if query_country and candidate_country:
            base += 0.04 if query_country == candidate_country else -0.08
        base = max(0.0, min(1.0, base))
        if base > best.score:
            best = MatchScore(round(base, 4), candidate, {k: round(v, 4) for k, v in f.items()})
    return best


def exact_match(query: str, candidates: list[str]) -> bool:
    """The baseline screeners still use: normalised string equality."""
    q = normalize(query)
    return any(q == normalize(c) for c in candidates)
