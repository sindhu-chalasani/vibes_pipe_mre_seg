"""
Group scans by person so train/val/test never share a person.

Scan ids often carry a session suffix, e.g. 2023-U7487-0632-LK-01 and
2023-U7487-0632-LK-02 are two scans of the same person. If one lands in train and the
other in test, the test score is optimistic. The person key is the id with a trailing
-NN / _NN session number removed (ids without one, like G009, are their own person).
Pass a different regex if your ids follow another convention: its first capture group
is the person key.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional

DEFAULT_PERSON_REGEX = r"^(.+?)[-_]\d{1,2}$"


def person_key(scan_id: str, regex: Optional[str] = DEFAULT_PERSON_REGEX) -> str:
    if not regex:
        return str(scan_id)
    m = re.match(regex, str(scan_id))
    return m.group(1) if m else str(scan_id)


def find_split_leaks(pairs: Iterable[Dict[str, Any]], regex: Optional[str] = DEFAULT_PERSON_REGEX) -> Dict[str, Dict[str, List[str]]]:
    """{person: {split: [scan ids]}} for every person whose scans are in more than one split."""
    by_person: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    for p in pairs:
        if p.get("split") in (None, "excluded"):
            continue
        by_person[person_key(p["id"], regex)][p["split"]].append(str(p["id"]))
    return {k: dict(v) for k, v in by_person.items() if len(v) > 1}


def format_leaks(leaks: Dict[str, Dict[str, List[str]]], limit: int = 10) -> str:
    lines = [f"⚠  {len(leaks)} person(s) have scans in more than one split "
             f"(test/val scores will be optimistic):"]
    for person, splits in list(leaks.items())[:limit]:
        lines.append(f"     {person}: " + ", ".join(f"{s}={ids}" for s, ids in sorted(splits.items())))
    if len(leaks) > limit:
        lines.append(f"     ... and {len(leaks) - limit} more")
    return "\n".join(lines)


def assign_grouped_splits(
    pairs: List[Dict[str, Any]],
    *,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 0,
    shuffle: bool = True,
    regex: Optional[str] = DEFAULT_PERSON_REGEX,
) -> None:
    """Assign split per person (all their scans together), filling train then val then
    test until each reaches its share of scans. Records meta.person on each pair."""
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in pairs:
        key = person_key(p["id"], regex)
        groups[key].append(p)
        p.setdefault("meta", {})["person"] = key

    keys = sorted(groups)
    if shuffle:
        random.Random(seed).shuffle(keys)

    n = len(pairs)
    targets = [("train", n * train_ratio), ("val", n * (train_ratio + val_ratio))]
    filled = 0
    for key in keys:
        split = next((name for name, upto in targets if filled < upto), "test")
        for p in groups[key]:
            p["split"] = split
        filled += len(groups[key])
