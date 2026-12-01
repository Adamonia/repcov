import json

from repcov import realword as R
from repcov.textproc import corrupt_text

TEXT = "the patient got a new stent after the second heart attack in may"


def test_same_positions_as_pseudo_words():
    words = ["indemnification", "licensee", "warranty"]
    a = corrupt_text(TEXT, 0.2, 2, "d1", set()).split()
    b = R.corrupt_text_real(TEXT, 0.2, 2, "d1", words).split()
    o = TEXT.split()
    pa = [i for i in range(len(o)) if a[i] != o[i]]
    pb = [i for i in range(len(o)) if b[i] != o[i]]
    assert pa == pb and pb
    assert all(b[i] in words for i in pb)


def test_deterministic_and_rho_zero():
    w = ["licensee", "warranty"]
    assert R.corrupt_text_real(TEXT, 0.2, 1, "d", w) == R.corrupt_text_real(TEXT, 0.2, 1, "d", w)
    assert R.corrupt_text_real(TEXT, 0.0, 1, "d", w) == TEXT


def _write(root, name, lang, texts):
    d = root / name
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps(dict(name=name, language=lang)), encoding="utf-8")
    for s in ("train", "dev", "test"):
        with open(d / f"{s}.jsonl", "w", encoding="utf-8") as f:
            for i, t in enumerate(texts):
                f.write(json.dumps(dict(id=f"{s}-{i}", text=t, label="a")) + "\n")


def test_lexicon_rules(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "DOMAIN_GROUP", {"news": "news", "law": "law", "news2": "news"})
    _write(tmp_path, "news", "en", ["the market rose today"] * 3)
    _write(tmp_path, "news2", "en", ["the warranty market"] * 9)          # same domain: no donor
    _write(tmp_path, "law", "en", ["The licensee gives a warranty to Smith market"] * 9)
    lex = R.build_lexicon("news", root=tmp_path)
    words = [w for w, _, _ in lex["words"]]
    assert lex["donors"] == ["law"]
    assert "warranty" in words and "licensee" in words
    assert "market" not in words      # occurs in the target
    assert "smith" not in words       # a name: always capitalised
