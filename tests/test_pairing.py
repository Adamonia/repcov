import json
from pathlib import Path

import pytest
import yaml

from repcov import pairing, run

ROOT = Path(run.__file__).resolve().parents[1]
REG = yaml.safe_load((ROOT / "data" / "registry.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("domain,lang,expected", [
    ("medical abstracts (MeSH disease categories)", "en", "biomedbert"),
    ("biomedical (PubMed abstracts)", "en", "biomedbert"),
    ("clinical_patient_text", "en", "biomedbert"),
    ("legal", "en", "legal_bert"),
    ("financial news (Reuters-21578)", "en", "sec_bert_base"),
    ("finance", "en", "sec_bert_base"),
    ("scientific_literature", "en", "scibert"),
    ("software_engineering", "en", "codebert"),
    ("software_security", "C source code (not natural language)", "codebert"),
    ("cybersecurity", "en", "codebert"),
    ("legal_pl", "pl", "herbert_base_cased"),
    ("general_consumer_reviews_pl", "pl", "herbert_base_cased"),
    ("general news", "en", None),
    ("general (movie reviews)", "en", None),
    ("general (Usenet newsgroup posts)", "en", None),
    ("patents", "en", None),
])
def test_domain_encoder_rule(domain, lang, expected):
    assert pairing.domain_encoder_name(domain, lang) == expected


def test_model_tokens_and_prefix():
    ids = lambda t, d, l: pairing.models_for(t, d, l, REG)
    assert ids("@general_encoder", "x", "en") == ["FacebookAI/roberta-base"]
    assert ids("@general_encoder", "x", "pl") == ["FacebookAI/xlm-roberta-base"]
    assert ids("@bert_base_en", "x", "pl") == []
    assert ids("@domain_encoder", "general news", "en") == []
    assert ids("@frozen_embedders", "x", "en") == ["Qwen/Qwen3-Embedding-0.6B", "BAAI/bge-base-en-v1.5"]
    assert ids("@frozen_embedders", "x", "pl") == ["Qwen/Qwen3-Embedding-0.6B", "intfloat/multilingual-e5-base"]
    assert pairing.prefix_for(REG, "intfloat/multilingual-e5-base") == "query: "
    assert pairing.prefix_for(REG, "Qwen/Qwen3-Embedding-0.6B") == ""
    assert pairing.prefix_for(REG, "BAAI/bge-base-en-v1.5") == ""
    reg2 = {"models": [{"name": "m", "hf_id": "org/m", "prefix": "passage: "}]}
    assert pairing.prefix_for(reg2, "org/m") == "passage: "
    with pytest.raises(KeyError):
        pairing.model_id({"models": []}, "roberta_base")


def fake_root(tmp_path):
    for d in REG["datasets"]:
        f = tmp_path / d["name"]
        f.mkdir()
        meta = dict(name=d["name"], domain=d.get("domain"), language=d.get("language"),
                    n_train=2000, n_dev=200, n_test=500)
        (f / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        for s in ("train", "dev", "test"):
            (f / f"{s}.jsonl").write_text("", encoding="utf-8")
    return tmp_path


def test_grid_pc_resolves_against_registry(tmp_path, capsys):
    root = fake_root(tmp_path)
    grid = yaml.safe_load((ROOT / "configs" / "grid_pc.yaml").read_text(encoding="utf-8"))
    runs = run.expand_grid(grid, registry=REG, root=root)
    names = {d["name"] for d in REG["datasets"]}
    hf_ids = {m["hf_id"] for m in REG["models"]}
    assert {c["dataset"] for _, c, _ in runs} == names  # no unresolved dataset name
    for _, c, _ in runs:
        assert run.dataset_available(c["dataset"], root)
        if c["model"] in ("finetune", "frozen_lr"):
            assert c["rep"] in hf_ids, c["rep"]
        assert not str(c["rep"]).startswith("@")
    # pairing: the Polish datasets get xlm-roberta + HerBERT, general datasets no domain encoder
    ft = {}
    for b, c, _ in runs:
        if b == "P1_core":
            ft.setdefault(c["dataset"], set()).add(c["rep"])
    assert ft["polemo2_in"] == {"FacebookAI/xlm-roberta-base", "allegro/herbert-base-cased"}
    assert ft["lex_ledgar"] == {"FacebookAI/roberta-base", "nlpaueb/legal-bert-base-uncased"}
    assert ft["patent_abstracts"] == {"FacebookAI/roberta-base"}
    fz = {c["rep"] for b, c, _ in runs if b == "P2_frozen" and c["dataset"] == "abusive_clauses_pl"}
    assert fz == {"Qwen/Qwen3-Embedding-0.6B", "intfloat/multilingual-e5-base"}
    assert not any(c["rep"].endswith("bert-base-uncased") and c["dataset"].endswith("_pl")
                   for b, c, _ in runs if b == "P1_bert")
    # block order: phase 1 blocks come before phase 2 blocks
    order = list(dict.fromkeys(b for b, _, _ in runs))
    ph = {b["name"]: b["phase"] for b in grid["blocks"]}
    assert [ph[b] for b in order] == sorted(ph[b] for b in order)
    # --list prints per-block and cumulative hours, phase totals, and the pairing table
    run.main(["--list", "--grid", str(ROOT / "configs" / "grid_pc.yaml"), "--device", "cuda",
              "--data-root", str(root)])
    out = capsys.readouterr().out
    assert "PHASE 1 total" in out and "GRAND TOTAL" in out and "cumulative h" in out
    assert "allegro/herbert-base-cased" in out and "multilingual-e5-base" in out
