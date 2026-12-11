"""Rule-based parsing of core lithological descriptions into attributes and facies labels.

Core descriptions are written in terse, abbreviated shorthand, for example
``"ss, bf/y/lt gr, m/f gn, mod std, sub ang, w cmtd, mica rich lam + diss, occ fe oxide."``.
This module reads such text deterministically:

1. The text is split into clauses (``,`` ``;`` ``+``) and each clause is matched against the
   vocabulary in ``Config.CORE_DESCRIPTION_VOCAB`` (lithology, grain size, sorting, roundness,
   cement, matrix, structures, accessory minerals, colour).
2. Context-dependent abbreviations are resolved by pattern (``"m/f gn"`` is a grain-size range,
   while ``"lt gr"`` is a colour).
3. Features qualified as minor (``occ``, ``little``, ``some`` ...) are kept apart from the
   dominant features so they do not define the facies.
4. "As above" / "ditto" lines inherit the previous description of the same well (by depth).
5. The attributes are mapped to a short list of facies groups (``Config.CORE_FACIES_GROUPS``,
   at most ten) ordered best to worst reservoir quality. The worst matching group wins, so the
   limiting factor (cement, clay matrix, baffling laminae, poor sorting) sets the group. An
   expanded descriptive label (``derive_facies_label``) is available for detail.

The same text always gives the same label, regardless of which other samples are present, so
labels are comparable across wells and stable when data is added.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

import pandas as pd

from quick_pp.config import Config

MAX_FACIES_LEVEL = 3
UNCLASSIFIED = "Unclassified"
OTHER = "Other"

# Special-case flags that change the facies (as modifiers); other flags are reported only.
_FACIES_FLAGS = {"FRACTURED": "fractured", "VUGGY": "vuggy"}

_DITTO_RE = re.compile(
    r"^\s*(?:(?:as\s+above|ditto|same\s+as\s+above|same)(?![a-z0-9])"
    r"|do\.?\s*$|[\"\u3003]+\s*$)[\s.,;:]*(?P<rest>.*)$",
    re.IGNORECASE | re.DOTALL,
)
_CLAUSE_SPLIT_RE = re.compile(r"[,;+\n\r]+")
_LIGHT_DARK = {"lt": "light", "light": "light", "dk": "dark", "dark": "dark"}
_SINGLE_KEYS = (
    "lithology",
    "grain_size",
    "sorting",
    "roundness",
    "induration",
    "cementation",
    "cement",
    "matrix",
)
_LIST_KEYS = ("structures", "accessories", "minor_features", "colour", "flags")


def _norm_key(text: str) -> str:
    return re.sub(r"[\s\-/]+", "", text.lower())


def _alias_regex(alias: str) -> str:
    """Regex for an alias in which spaces and hyphens between words are optional."""
    parts = [re.escape(p) for p in re.split(r"[\s\-/]+", alias.strip().lower()) if p]
    return r"[\s\-/]*".join(parts)


class _AliasSet:
    """Whole-word, case-insensitive matcher mapping aliases to canonical terms."""

    def __init__(self, mapping: dict[str, Iterable[str]]):
        self.order = {canon: i for i, canon in enumerate(mapping)}
        self.lookup: dict[str, str] = {}
        patterns: dict[str, int] = {}  # regex -> normalised alias length
        for canon, aliases in mapping.items():
            for alias in (canon, *aliases):
                key = _norm_key(alias)
                if not key:
                    continue
                self.lookup.setdefault(key, canon)
                # Aliases that differ only by separators ("vw", "v w") share a key but need
                # different regexes, so every distinct regex is kept.
                patterns.setdefault(_alias_regex(alias), len(key))
        # Longest alias first so the longest match wins at a given start position.
        self.alt = "|".join(sorted(patterns, key=lambda rx: -patterns[rx]))
        self.regex = (
            re.compile(rf"(?<![a-z0-9])(?:{self.alt})(?![a-z0-9])")
            if self.alt
            else re.compile(r"(?!x)x")
        )

    def canon(self, matched: str) -> str | None:
        return self.lookup.get(_norm_key(matched))

    def scan(self, text: str) -> list[tuple[int, int, str]]:
        return [
            (m.start(), m.end(), self.canon(m.group()))
            for m in self.regex.finditer(text)
            if self.canon(m.group())
        ]


class _Vocabulary:
    """Compiled vocabulary (built once per call, not per description)."""

    def __init__(self, vocab: dict[str, Any] | None = None):
        v = {**Config.CORE_DESCRIPTION_VOCAB, **(vocab or {})}
        self.lithology = _AliasSet(v["LITHOLOGY"])
        self.size = _AliasSet(v["GRAIN_SIZE"])
        self.degree = _AliasSet(v["DEGREE"])
        self.roundness = _AliasSet(v["ROUNDNESS"])
        self.induration_state = _AliasSet(v["INDURATION_STATE"])
        self.cement_type = _AliasSet(v["CEMENT_TYPE"])
        self.matrix = _AliasSet(v["MATRIX"])
        self.structure = _AliasSet(v["STRUCTURE"])
        self.accessory = _AliasSet(v["ACCESSORY"])
        self.colour = _AliasSet(v["COLOUR"])

        b = r"(?<![a-z0-9])"
        e = r"(?![a-z0-9])"
        sz, dg = self.size.alt, self.degree.alt
        # "m/f gn", "fine to medium grained", "vf-f gr": a size (or range) followed by a grain token.
        self.grain_re = re.compile(
            rf"{b}(?P<a>{sz})(?:\s*(?:/|-|&|to)\s*(?P<b>{sz}))?[\s\-/]*"
            rf"(?P<t>grained|grains|grain|grn|gn|gr){e}"
        )
        # Words after which a bare "gr" is a colour ("bf/m gr", "lt gr"), not a grain token.
        self.colour_context = set(self.colour.lookup) | {"lt", "dk", "light", "dark"}
        self.sorting_re = re.compile(
            rf"{b}(?P<q>{dg})[\s\-]*(?:sorted|sorting|sort|srtd|srt|std){e}"
        )
        self.induration_re = re.compile(
            rf"{b}(?P<q>{dg})[\s\-]*(?:indurated|induration|ind){e}"
        )
        self.cement_degree_re = re.compile(
            rf"{b}(?P<q>{dg})[\s\-]*(?:cemented|cementation|cement|cmtd|cmt){e}"
        )
        self.cement_type_re = re.compile(
            rf"{b}(?P<q>{self.cement_type.alt})[\s\-]*(?:cemented|cement|cmtd|cmt){e}"
        )
        self.colour_re = re.compile(
            rf"{b}(?:(?P<v>v(?:ery)?[\s\-]*)?(?P<m>lt|light|dk|dark)[\s\-]*)?"
            rf"(?P<c>{self.colour.alt}){e}"
        )
        minor = [m for m in v.get("MINOR_QUALIFIERS", []) if m]
        self.minor_re = (
            re.compile(rf"{b}(?:{'|'.join(_alias_regex(m) for m in minor)}){e}")
            if minor
            else re.compile(r"(?!x)x")
        )
        self.flags: list[tuple[re.Pattern, str]] = [
            (
                re.compile(
                    rf"(?<![a-z0-9])(?<!non[\s\-])(?<!not\s)(?<!no\s){re.escape(p.lower())}"
                ),
                flag,
            )
            for p, flag in v.get(
                "SPECIAL_CASES", Config.CORE_SPECIAL_CASE_DESCRIPTIONS
            ).items()
        ]


_DEFAULT_VOCAB: _Vocabulary | None = None


def _get_vocab(vocab: dict[str, Any] | None) -> _Vocabulary:
    global _DEFAULT_VOCAB
    if vocab:
        return _Vocabulary(vocab)
    if _DEFAULT_VOCAB is None:
        _DEFAULT_VOCAB = _Vocabulary()
    return _DEFAULT_VOCAB


def _empty() -> dict[str, Any]:
    out: dict[str, Any] = dict.fromkeys(_SINGLE_KEYS)
    out.update({k: [] for k in _LIST_KEYS})
    out["inherited"] = False
    return out


def _copy(attrs: dict[str, Any]) -> dict[str, Any]:
    return {k: (list(v) if isinstance(v, list) else v) for k, v in attrs.items()}


def _blank(text: str, spans: Iterable[tuple[int, int]]) -> str:
    """Replace matched spans with spaces so later passes cannot re-match them (indices are kept)."""
    chars = list(text)
    for s, e in spans:
        chars[s:e] = " " * (e - s)
    return "".join(chars)


def _add(lst: list[str], item: str | None) -> None:
    if item and item not in lst:
        lst.append(item)


def _parse_clause(clause: str, c: _Vocabulary, out: dict[str, Any]) -> None:
    work = clause

    def is_minor(start: int) -> bool:
        return c.minor_re.search(clause, 0, start) is not None

    # Cement type ("calc cmt"), then cement degree ("w cmtd"), then induration ("w ind").
    spans = []
    for m in c.cement_type_re.finditer(work):
        canon = c.cement_type.canon(m.group("q"))
        if canon:
            if is_minor(m.start()):
                _add(out["minor_features"], f"{canon} cement")
            elif out["cement"] is None:
                out["cement"] = canon
        spans.append((m.start(), m.end()))
    work = _blank(work, spans)

    spans = []
    for m in c.cement_degree_re.finditer(work):
        deg = c.degree.canon(m.group("q"))
        if deg and out["cementation"] is None and not is_minor(m.start()):
            out["cementation"] = f"{deg} cemented"
        spans.append((m.start(), m.end()))
    work = _blank(work, spans)

    spans = []
    for m in c.induration_re.finditer(work):
        deg = c.degree.canon(m.group("q"))
        if deg and out["induration"] is None:
            out["induration"] = f"{deg} indurated"
        spans.append((m.start(), m.end()))
    work = _blank(work, spans)

    spans = c.induration_state.scan(work)
    for s, _, canon in spans:
        if out["induration"] is None and not is_minor(s):
            out["induration"] = canon
    work = _blank(work, [(s, e) for s, e, _ in spans])

    spans = c.matrix.scan(work)
    for s, _, canon in spans:
        if is_minor(s):
            _add(out["minor_features"], canon)
        elif out["matrix"] is None:
            out["matrix"] = canon
    work = _blank(work, [(s, e) for s, e, _ in spans])

    # Grain size must be read before colour so "lt gr" (colour) is not confused with "m gr" (grain).
    spans = []
    for m in c.grain_re.finditer(work):
        if m.group("t") == "gr":
            # "gr" is ambiguous: grey after "/" or a colour word, grain otherwise.
            before = work[: m.start()].rstrip()
            last_word = re.split(r"[\s/\-]+", before)[-1] if before else ""
            if before.endswith("/") or last_word in c.colour_context:
                continue
        if out["grain_size"] is None:
            sizes = {c.size.canon(m.group("a"))}
            if m.group("b"):
                sizes.add(c.size.canon(m.group("b")))
            sizes.discard(None)
            if sizes:
                ordered = sorted(sizes, key=lambda s: c.size.order[s])
                out["grain_size"] = (
                    ordered[0] if len(ordered) == 1 else f"{ordered[0]}-{ordered[-1]}"
                )
        spans.append((m.start(), m.end()))
    work = _blank(work, spans)

    spans = []
    for m in c.sorting_re.finditer(work):
        if out["sorting"] is None:
            out["sorting"] = c.degree.canon(m.group("q"))
        spans.append((m.start(), m.end()))
    work = _blank(work, spans)

    spans = c.roundness.scan(work)
    if spans and out["roundness"] is None:
        names: list[str] = []
        for _, _, canon in spans:
            _add(names, canon)
        out["roundness"] = "-".join(names)
    work = _blank(work, [(s, e) for s, e, _ in spans])

    spans = c.structure.scan(work)
    for s, _, canon in spans:
        _add(out["minor_features"] if is_minor(s) else out["structures"], canon)
    work = _blank(work, [(s, e) for s, e, _ in spans])

    spans = c.accessory.scan(work)
    for s, _, canon in spans:
        _add(out["minor_features"] if is_minor(s) else out["accessories"], canon)
    work = _blank(work, [(s, e) for s, e, _ in spans])

    spans = []
    for m in c.colour_re.finditer(work):
        canon = c.colour.canon(m.group("c"))
        if canon:
            shade = _LIGHT_DARK.get(m.group("m") or "")
            prefix = f"{'very ' if m.group('v') else ''}{shade} " if shade else ""
            _add(out["colour"], f"{prefix}{canon}")
        spans.append((m.start(), m.end()))
    work = _blank(work, spans)

    if out["lithology"] is None:
        hits = c.lithology.scan(work)
        if hits:
            out["lithology"] = hits[0][2]


def _parse_text(text: str, c: _Vocabulary) -> dict[str, Any]:
    lowered = text.lower()
    out = _empty()
    for rx, flag in c.flags:
        if rx.search(lowered):
            _add(out["flags"], flag)
    for clause in _CLAUSE_SPLIT_RE.split(lowered):
        if clause.strip():
            _parse_clause(clause, c, out)
    return out


def _clean(value: Any) -> str:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    text = str(value).strip()
    return "" if text.lower() in ("nan", "none", "null") else text


def _merge(base: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Overlay ``new`` on the inherited ``base`` ("as above, but ...")."""
    merged = _copy(base)
    for k in _SINGLE_KEYS:
        if new.get(k) is not None:
            merged[k] = new[k]
    for k in _LIST_KEYS:
        for item in new.get(k, []):
            _add(merged[k], item)
    merged["inherited"] = True
    return merged


def parse_core_description(
    text: Any, vocab: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Parse one description into attributes.

    Args:
        text: Raw description text (None/NaN gives an empty result).
        vocab: Optional per-category overrides of ``Config.CORE_DESCRIPTION_VOCAB``.

    Returns:
        dict: ``lithology``, ``grain_size`` (e.g. ``'fine-medium'``), ``sorting``, ``roundness``,
        ``induration``, ``cementation``, ``cement`` (type), ``matrix``, ``structures``,
        ``accessories``, ``minor_features``, ``colour``, ``flags`` and ``inherited``.
    """
    cleaned = _clean(text)
    return _parse_text(cleaned, _get_vocab(vocab)) if cleaned else _empty()


def parse_core_descriptions(
    descriptions: Sequence[Any],
    well_names: Sequence[Any] | None = None,
    depths: Sequence[Any] | None = None,
    vocab: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Parse many descriptions, resolving "as above" / "ditto" lines within each well by depth.

    Args:
        descriptions (Sequence): Raw description strings (or None/NaN).
        well_names (Sequence, optional): Well name per sample for ditto scoping.
        depths (Sequence, optional): Sample depths for depth-ordered ditto resolution.
        vocab (dict, optional): Optional overrides of ``Config.CORE_DESCRIPTION_VOCAB``.

    Returns:
        list[dict]: Parsed attribute dictionaries in the original input order.
    """
    c = _get_vocab(vocab)
    n = len(descriptions)
    wells = list(well_names) if well_names is not None else [None] * n
    if len(wells) != n or (depths is not None and len(depths) != n):
        raise ValueError("descriptions, well_names and depths must have equal length")

    def depth_key(i: int) -> float:
        if depths is None:
            return 0.0
        d = pd.to_numeric(depths[i], errors="coerce")
        return float(d) if pd.notna(d) else float("inf")

    order = sorted(range(n), key=lambda i: (str(wells[i]), depth_key(i), i))
    results: list[dict[str, Any]] = [_empty() for _ in range(n)]
    previous: dict[Any, dict[str, Any]] = {}
    cache: dict[str, dict[str, Any]] = {}

    def parsed(text: str) -> dict[str, Any]:
        if text not in cache:
            cache[text] = _parse_text(text, c)
        return _copy(cache[text])

    for i in order:
        text = _clean(descriptions[i])
        if not text:
            continue
        ditto = _DITTO_RE.match(text)
        if ditto:
            base = previous.get(wells[i])
            rest = ditto.group("rest").strip()
            new = parsed(rest) if rest else _empty()
            attrs = _merge(base, new) if base is not None else new
        else:
            attrs = parsed(text)
        results[i] = attrs
        if attrs["lithology"]:
            previous[wells[i]] = attrs
    return results


def derive_facies_label(attrs: dict[str, Any], level: int = 2) -> str | None:
    """Build a facies label from parsed attributes.

    Levels:
        1. lithology and grain size, e.g. ``'Sandstone, fine-medium'``
        2. level 1 plus the single most significant modifier (fracture/vug flag, cement type,
           matrix, structure or accessory, in that priority), e.g. ``'Sandstone, medium, clay matrix'``
        3. level 1 plus up to four modifiers

    Minor features (``occ``, ``little`` ...) never appear in labels. Returns None when the
    description has no recognisable lithology.

    Args:
        attrs (dict): Parsed attribute dictionary from :func:`parse_core_description`.
        level (int, optional): Granularity level (1 to ``MAX_FACIES_LEVEL``). Defaults to 2.

    Returns:
        str or None: Concise descriptive facies label, or None when unrecognised.
    """
    level = max(1, min(int(level), MAX_FACIES_LEVEL))
    lith = attrs.get("lithology")
    if not lith:
        return "Rubble" if "RUBBLE" in (attrs.get("flags") or []) else None
    parts = [str(lith).capitalize()]
    if attrs.get("grain_size"):
        parts.append(str(attrs["grain_size"]))
    if level >= 2:
        candidates = [
            _FACIES_FLAGS[f] for f in attrs.get("flags") or [] if f in _FACIES_FLAGS
        ]
        if attrs.get("cement"):
            candidates.append(f"{attrs['cement']}-cemented")
        if attrs.get("matrix"):
            candidates.append(str(attrs["matrix"]))
        candidates.extend((attrs.get("structures") or [])[:1])
        candidates.extend((attrs.get("accessories") or [])[:1])
        parts.extend(candidates[: 1 if level == 2 else 4])
    return ", ".join(parts)


def derive_facies_labels(
    attrs_list: Sequence[dict[str, Any]], level: int = 2, min_class_size: int = 1
) -> list[str | None]:
    """Derive labels for all samples, backing off rare labels to coarser levels.

    A label is used only when at least ``min_class_size`` samples share it at that level;
    otherwise the next coarser level is tried. If even the level-1 label is rarer than the
    threshold the sample is labelled ``'Other'``.

    Args:
        attrs_list (Sequence[dict]): Parsed attribute dicts.
        level (int, optional): Starting granularity level (1–3). Defaults to 2.
        min_class_size (int, optional): Minimum sample support before backing off. Defaults to 1.

    Returns:
        list[str | None]: Derived facies labels in input order.
    """
    level = max(1, min(int(level), MAX_FACIES_LEVEL))
    min_class_size = max(1, int(min_class_size))
    by_level = {
        lv: [derive_facies_label(a, lv) for a in attrs_list]
        for lv in range(1, level + 1)
    }
    counts = {lv: Counter(lab for lab in labs if lab) for lv, labs in by_level.items()}
    labels: list[str | None] = []
    for i in range(len(attrs_list)):
        chosen = None
        for lv in range(level, 0, -1):
            lab = by_level[lv][i]
            if lab and counts[lv][lab] >= min_class_size:
                chosen = lab
                break
        if chosen is None and by_level[1][i]:
            chosen = OTHER
        labels.append(chosen)
    return labels


def derive_facies(
    descriptions: Sequence[Any],
    well_names: Sequence[Any] | None = None,
    depths: Sequence[Any] | None = None,
    level: int = 2,
    min_class_size: int = 1,
    vocab: dict[str, Any] | None = None,
) -> tuple[list[str | None], list[dict[str, Any]]]:
    """Parse descriptions and derive facies labels.

    Args:
        descriptions (Sequence): Raw core description strings.
        well_names (Sequence, optional): Well names for ditto inheritance.
        depths (Sequence, optional): Depths for ditto ordering.
        level (int, optional): Label granularity (1–3). Defaults to 2.
        min_class_size (int, optional): Minimum support per label. Defaults to 1.
        vocab (dict, optional): Optional vocabulary overrides.

    Returns:
        tuple: ``(labels, attributes)`` in input order; a label is None when no lithology was found.
    """
    attrs = parse_core_descriptions(descriptions, well_names, depths, vocab)
    return derive_facies_labels(attrs, level, min_class_size), attrs


# --------------------------------------------------------------------------------------
# Facies groups (small, quality-ordered set derived from the parsed attributes)
# --------------------------------------------------------------------------------------


def _grain_class(grain_size: str | None, vocab: dict[str, Any]) -> str:
    """Classify a grain size (or range, e.g. ``'fine-medium'``) as coarse / medium / fine.

    The midpoint of the range is compared with the thresholds in
    ``Config.CORE_FACIES_FEATURES['GRAIN_CLASS_MIN']``. Returns ``'unspecified'`` when no size was read.
    """
    if not grain_size:
        return "unspecified"
    order = {name: i for i, name in enumerate(vocab["GRAIN_SIZE"])}
    ranks = [order[p] for p in str(grain_size).split("-") if p in order]
    if not ranks:
        return "unspecified"
    mid = (min(ranks) + max(ranks)) / 2.0
    thresholds = Config.CORE_FACIES_FEATURES["GRAIN_CLASS_MIN"]
    if mid >= thresholds["coarse"]:
        return "coarse"
    return "medium" if mid >= thresholds["medium"] else "fine"


def facies_features(
    attrs: dict[str, Any], vocab: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Reduce parsed attributes to the features the facies group rules match on.

    Features:
        family: lithology family (sandstone, fine_clastic, carbonate, conglomerate, other).
        grain_class: coarse / medium / fine / unspecified.
        grain_class_eff: grain class after downgrading one class for poor sorting.
        heterolithic: laminated, banded or lenticular fabric carrying mica, carbonaceous material or clasts.
        argillaceous: clay or silt matrix recorded as a main (not minor) feature.
        cemented: a typed cement (calcite, silica, dolomite, siderite ...) or a calcareous matrix.

    Only main features count; anything qualified as minor (``occ``, ``little`` ...) is ignored.

    Args:
        attrs (dict): Parsed attribute dictionary.
        vocab (dict, optional): Optional vocabulary overrides.

    Returns:
        dict: Reduced feature dictionary consumed by :func:`assign_facies_group`.
    """
    cfg = Config.CORE_FACIES_FEATURES
    merged_vocab = {**Config.CORE_DESCRIPTION_VOCAB, **(vocab or {})}
    family = cfg["LITHOLOGY_FAMILY"].get(attrs.get("lithology") or "")
    grain_class = _grain_class(attrs.get("grain_size"), merged_vocab)
    grain_class_eff = grain_class
    if attrs.get("sorting") in cfg["POOR_SORTING"]:
        grain_class_eff = {"coarse": "medium", "medium": "fine"}.get(
            grain_class, grain_class
        )
    structures = set(attrs.get("structures") or [])
    accessories = set(attrs.get("accessories") or [])
    matrix = attrs.get("matrix")
    return {
        "family": family,
        "grain_class": grain_class,
        "grain_class_eff": grain_class_eff,
        "heterolithic": bool(structures & set(cfg["HETEROLITHIC_STRUCTURES"]))
        and bool(accessories & set(cfg["HETEROLITHIC_ACCESSORIES"])),
        "argillaceous": matrix in cfg["ARGILLACEOUS_MATRIX"],
        "cemented": bool(attrs.get("cement")) or matrix in cfg["CEMENTING_MATRIX"],
    }


def _rule_matches(when: dict[str, Any], features: dict[str, Any]) -> bool:
    for key, want in when.items():
        value = features.get(key)
        if isinstance(want, (list, tuple, set)):
            if value not in want:
                return False
        elif value != want:
            return False
    return True


def facies_group_ranks(
    groups: Sequence[dict[str, Any]] | None = None,
) -> dict[str, int]:
    """Quality rank (1 = best) of each ranked group, from its position in the rule list.

    Args:
        groups (Sequence[dict], optional): Facies group rule definitions. Defaults to
            ``Config.CORE_FACIES_GROUPS``.

    Returns:
        dict[str, int]: Mapping of group name to 1-based reservoir quality rank.
    """
    groups = groups or Config.CORE_FACIES_GROUPS
    ranks: dict[str, int] = {}
    for g in groups:
        if g.get("ranked", True):
            ranks[g["name"]] = len(ranks) + 1
    return ranks


def assign_facies_group(
    attrs: dict[str, Any],
    groups: Sequence[dict[str, Any]] | None = None,
    vocab: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Assign the facies group for one parsed description.

    The groups are ordered best to worst. The WORST matching group wins, so the limiting factor
    (cement, clay matrix, baffling laminae, poor sorting) controls the group instead of the
    best-looking attribute. Returns None when no group matches (e.g. no lithology was found).

    Args:
        attrs (dict): Parsed attribute dictionary.
        groups (Sequence[dict], optional): Facies group definitions. Defaults to
            ``Config.CORE_FACIES_GROUPS``.
        vocab (dict, optional): Optional vocabulary overrides.

    Returns:
        dict or None: ``{'name', 'rank'}``; ``rank`` is None for groups outside the quality ranking.
    """
    groups = groups or Config.CORE_FACIES_GROUPS
    features = facies_features(attrs, vocab)
    chosen = None
    for g in groups:
        if _rule_matches(g.get("when", {}), features):
            chosen = g
    if chosen is None:
        return None
    return {
        "name": chosen["name"],
        "rank": facies_group_ranks(groups).get(chosen["name"]),
    }


def classify_core_descriptions(
    descriptions: Sequence[Any],
    well_names: Sequence[Any] | None = None,
    depths: Sequence[Any] | None = None,
    vocab: dict[str, Any] | None = None,
    groups: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Parse descriptions and assign each to a facies group.

    Args:
        descriptions (Sequence): Raw core description strings.
        well_names (Sequence, optional): Well names for ditto resolution.
        depths (Sequence, optional): Sample depths for ditto ordering.
        vocab (dict, optional): Optional vocabulary overrides.
        groups (Sequence[dict], optional): Optional facies group rules.

    Returns:
        list[dict]: In input order, dicts with ``facies`` (group name or None), ``rank``
        (quality rank or None), ``detail`` (expanded descriptive label), and ``attributes``.
    """
    attrs_list = parse_core_descriptions(descriptions, well_names, depths, vocab)
    out = []
    for attrs in attrs_list:
        group = assign_facies_group(attrs, groups, vocab)
        out.append(
            {
                "facies": group["name"] if group else None,
                "rank": group["rank"] if group else None,
                "detail": derive_facies_label(attrs, MAX_FACIES_LEVEL),
                "attributes": attrs,
            }
        )
    return out
