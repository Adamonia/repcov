import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "data_prep"))
import new_pairs as E  # noqa: E402


def _dom(name, counts, start):
    def part(k, tag):
        return [{"id": f"{tag}{y}{i}", "text": f"{name} {tag} {y} {i + start}", "label": y} for y, n in counts.items() for i in range(max(1, n // k))]
    return E.Domain(name, "en", name, ["a", "b", "c"], part(1, "tr"), part(10, "dv"), part(5, "te"), "x")


def test_rare_labels_are_dropped_on_both_sides(tmp_path):
    pair = E.build_one("p", lambda: _dom("s", dict(a=100, b=100, c=100), 0), lambda: _dom("t", dict(a=100, b=100, c=20), 0), str(tmp_path))
    assert pair
    folder = tmp_path / "p__s__to__t"
    labels = {__import__("json").loads(x)["label"] for x in open(folder / "train.jsonl", encoding="utf-8")}
    assert labels == {"a", "b"}
    assert (tmp_path / "p__t__to__s" / "test_in.jsonl").is_file()


def test_groups_stay_in_one_split():
    parts = E.by_group([(f"q{i // 3}", f"t{i}", "x") for i in range(300)])
    where = {}
    for k, part in enumerate(parts):
        for r in part:
            where.setdefault(int(r["text"][1:]) // 3, set()).add(k)
    assert all(len(v) == 1 for v in where.values()) and sum(map(len, parts)) == 300


def test_24_pairs_with_their_own_sources():
    assert len(E.PAIRS) == E.N_PAIRS == 24
    with pytest.raises(ValueError):
        E.keep_common(_dom("s", dict(a=100), 0), _dom("t", dict(b=100), 0))
