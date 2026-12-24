"""Which pretrained models go with which dataset. Names come from data/registry.yaml."""
from __future__ import annotations

import json
import re

GENERAL_ENCODER = {"en": "roberta_base", "pl": "xlm_roberta_base"}
BERT_EN = "bert_base_uncased"
FROZEN = {"en": ["qwen3_embedding_0_6b", "bge_base_en_v1_5"],
          "pl": ["qwen3_embedding_0_6b", "multilingual_e5_base"]}
POLISH_ENCODER = "herbert_base_cased"
# Review round (PROTOCOL item 17): newer encoders, one decoder LLM, and the general encoder from random weights.
MODERN = {"en": ["modernbert_base", "deberta_v3_base"], "pl": ["mdeberta_v3_base"]}  # ModernBERT is English only
DECODER_LLM = "qwen3_0_6b"
RANDOM_PREFIX = "random:"  # same architecture and tokenizer, weights from random initialisation


def split_random(rep: str) -> tuple[dict, str]:
    """("random:lr=3e-5,ep=30,p=8:org/model") -> ({"lr": 3e-5, "ep": 30, "p": 8}, "org/model").
    The short form "random:org/model" has no options and keeps the first recipe (PROTOCOL item 17)."""
    parts = str(rep).split(":")
    if parts[0] != "random":
        return {}, str(rep)
    opts = {}
    if len(parts) == 3:
        for kv in parts[1].split(","):
            k, v = kv.split("=")
            opts[k] = float(v) if k == "lr" else int(v)
    return opts, parts[-1]


# First rule that matches a keyword in the dataset domain wins. No match: no domain encoder.
DOMAIN_RULES = [
    (("legal",), "legal_bert"),
    (("medic", "biomed", "clinic", "health", "pubmed"), "biomedbert"),
    (("financ",), "sec_bert_base"),
    (("scien",), "scibert"),
    (("software", "security", "code"), "codebert"),
]


def lang_key(language) -> str:
    """'pl' for Polish, else 'en'."""
    return "pl" if str(language or "").lower() in ("pl", "polish") else "en"


def domain_encoder_name(domain, language) -> str | None:
    """Registry model name of the domain encoder, or None (general domains)."""
    if lang_key(language) == "pl":
        return POLISH_ENCODER
    d = str(domain or "").lower()
    for words, name in DOMAIN_RULES:
        if any(w in d for w in words):
            return name
    return None


def model_entry(registry: dict, name: str) -> dict:
    for m in registry.get("models") or []:
        if name in (m.get("name"), m.get("hf_id")):
            return m
    raise KeyError(f"model '{name}' is not in data/registry.yaml")


def model_id(registry: dict, name: str) -> str:
    return model_entry(registry, name)["hf_id"]


def prefix_for(registry: dict, hf_id: str) -> str:
    """Text prefix for an embedding model: registry field 'prefix', else 'query: ' for e5."""
    try:
        m = model_entry(registry, hf_id)
    except KeyError:
        m = {}
    if m.get("prefix") is not None:
        return str(m["prefix"])
    last = hf_id.lower().replace("\\", "/").split("/")[-1]
    return "query: " if re.search(r"(^|[-_])e5([-_]|$)", last) else ""


def models_for(token: str, domain, language, registry: dict) -> list[str]:
    """Expand a grid token to HF ids for one dataset. An empty list skips the dataset."""
    lang = lang_key(language)
    if token == "@general_encoder":
        return [model_id(registry, GENERAL_ENCODER[lang])]
    if token == "@bert_base_en":
        return [model_id(registry, BERT_EN)] if lang == "en" else []
    if token == "@domain_encoder":
        name = domain_encoder_name(domain, language)
        return [model_id(registry, name)] if name else []
    if token == "@random_general":
        return [RANDOM_PREFIX + model_id(registry, GENERAL_ENCODER[lang])]
    if token == "@modern_encoders":
        return [model_id(registry, n) for n in MODERN[lang]]
    if token == "@decoder_llm":
        return [model_id(registry, DECODER_LLM)]
    if token == "@frozen_embedders":
        return [model_id(registry, n) for n in FROZEN[lang]]
    raise ValueError(f"unknown model token: {token}")


MODEL_TOKENS = ("@general_encoder", "@bert_base_en", "@domain_encoder", "@frozen_embedders",
                "@random_general", "@modern_encoders", "@decoder_llm")


def dataset_info(name: str, registry: dict, root=None) -> dict:
    """domain and language: from meta.json if the dataset is processed, else from the registry."""
    from .data import data_root
    p = data_root(root) / name / "meta.json"
    if p.is_file():
        meta = json.loads(p.read_text(encoding="utf-8"))
        return dict(domain=meta.get("domain"), language=meta.get("language"))
    for d in registry.get("datasets") or []:
        if d.get("name") == name:
            return dict(domain=d.get("domain"), language=d.get("language"))
    return dict(domain=None, language=None)


def all_datasets(registry: dict, root=None) -> list[str]:
    """Processed datasets first, then registry datasets that are not processed yet."""
    from .data import data_root
    base = data_root(root)
    names = sorted(p.name for p in base.iterdir() if (p / "meta.json").is_file()) if base.is_dir() else []
    for d in registry.get("datasets") or []:
        if d.get("name") and d["name"] not in names:
            names.append(d["name"])
    return names
