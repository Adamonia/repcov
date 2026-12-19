"""Natural domain shifts (PROTOCOL item 16): train on a source domain, test on a target domain.

Each directed shift becomes one folder in data/shift/<pair>__<source>__to__<target>/ with
  train.jsonl, dev.jsonl   from the source domain (caps 20,000 and 2,000, stratified, seed 42);
  test.jsonl               the target-domain test set (cap 5,000), scored at level 0;
  test_in.jsonl            the source-domain test set (cap 5,000), scored at level -1;
  meta.json.
Test texts that also occur in the source train or dev split are dropped.

Run from the project root (needs internet for Hugging Face and the UCI repository):
    python data_prep\\shifts.py              (stage B)
    python data_prep\\shifts.py --list
    python data_prep\\shifts.py --only finance
A pair that fails is reported and skipped; the others are still written.
"""
import argparse
import html
import io
import json
import os
import re
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import common  # noqa: E402

OUT = os.path.join(ROOT, "data", "shift")
PROCESSED = os.path.join(ROOT, "data", "processed")
CAPS = {"train": 20000, "dev": 2000, "test": 5000}
SEED = 42
SENTIMENT3 = ["negative", "neutral", "positive"]


class Domain:
    """One side of a pair: its splits (lists of {"id", "text", "label"}) and where they come from."""

    def __init__(self, name, language, domain, label_names, train, dev, test, source):
        self.name, self.language, self.domain, self.label_names = name, language, domain, label_names
        self.train, self.dev, self.test, self.source = train, dev, test, source


# ------------------------------------------------------------------ helpers

def clean(text):
    text = html.unescape(str(text or "")).replace("<br />", " ").replace("<br/>", " ")
    return re.sub(r"\s+", " ", text).strip().strip('"').strip()


def rows(texts, labels, prefix):
    out = []
    for i, (t, lab) in enumerate(zip(texts, labels)):
        t = clean(t)
        if t and lab is not None:
            out.append({"id": f"{prefix}-{i}", "text": t, "label": str(lab)})
    return out


def sample(rs, n, seed=SEED):
    idx = common.stratified_indices([r["label"] for r in rs], n, seed)
    return [rs[i] for i in idx]


def split_off(rs, frac, seed=SEED):
    """Stratified split: (rest, part), part = frac of rs."""
    part = set(common.stratified_indices([r["label"] for r in rs], int(round(len(rs) * frac)), seed))
    return [r for i, r in enumerate(rs) if i not in part], [r for i, r in enumerate(rs) if i in part]


def three_way(rs, dev=0.1, test=0.1):
    rest, te = split_off(rs, test)
    tr, dv = split_off(rest, dev / (1 - test))
    return tr, dv, te


def stars3(r):
    r = int(r)
    return "negative" if r <= 4 else ("neutral" if r <= 6 else "positive")


def hf(name, **kw):
    from datasets import load_dataset
    return load_dataset(name, **kw)


def processed(name):
    folder = os.path.join(PROCESSED, name)
    with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    return meta, {s: common.read_jsonl(os.path.join(folder, f"{s}.jsonl")) for s in common.SPLITS}


# ------------------------------------------------------------------ domains of stage B

def imdb():
    ds = hf("stanfordnlp/imdb")
    names = ["negative", "positive"]
    tr = rows(ds["train"]["text"], [names[x] for x in ds["train"]["label"]], "train")
    tr, dv = split_off(tr, 0.1)
    te = rows(ds["test"]["text"], [names[x] for x in ds["test"]["label"]], "test")
    return Domain("imdb", "en", "movie reviews", names, tr, dv, te, "https://huggingface.co/datasets/stanfordnlp/imdb")


def yelp():
    ds = hf("fancyzhx/yelp_polarity")
    names = ["negative", "positive"]
    tr = rows(ds["train"]["text"], [names[x] for x in ds["train"]["label"]], "train")
    tr, dv = split_off(sample(tr, 30000), 0.1)
    te = rows(ds["test"]["text"], [names[x] for x in ds["test"]["label"]], "test")
    return Domain("yelp", "en", "business reviews", names, tr, dv, te,
                  "https://huggingface.co/datasets/fancyzhx/yelp_polarity")


def polemo_in():
    meta, s = processed("polemo2_in")
    return Domain("polemo_in", "pl", "medicine and hotel reviews", meta["label_names"], s["train"], s["dev"],
                  s["test"], meta.get("source_url"))


def polemo_out():
    meta, s = processed("polemo2_out")
    return Domain("polemo_out", "pl", "product and school reviews", meta["label_names"], [], [], s["test"],
                  meta.get("source_url"))


def drugs_com():
    ds = hf("lewtun/drug-reviews")
    tr = rows(ds["train"]["review"], [stars3(r) for r in ds["train"]["rating"]], "train")
    tr, dv = split_off(sample(tr, 30000), 0.1)
    te = rows(ds["test"]["review"], [stars3(r) for r in ds["test"]["rating"]], "test")
    return Domain("drugs_com", "en", "patient drug reviews (Drugs.com)", SENTIMENT3, tr, dv, te,
                  "https://huggingface.co/datasets/lewtun/drug-reviews")


DRUGLIB_URL = "https://archive.ics.uci.edu/static/public/461/drug+review+dataset+druglib+com.zip"


def druglib():
    import pandas as pd
    path = common.fetch(DRUGLIB_URL, os.path.join(ROOT, "data", "raw", "druglib.zip"))
    out = {}
    with zipfile.ZipFile(path) as z:
        for split, member in (("train", "drugLibTrain_raw.tsv"), ("test", "drugLibTest_raw.tsv")):
            m = next(n for n in z.namelist() if n.endswith(member))
            df = pd.read_csv(io.BytesIO(z.read(m)), sep="\t")
            text = df[["benefitsReview", "sideEffectsReview", "commentsReview"]].fillna("").astype(str) \
                .apply(lambda r: ". ".join(x.strip() for x in r if x.strip()), axis=1)
            out[split] = rows(text, [stars3(r) for r in df["rating"]], split)
    tr, dv = split_off(out["train"], 0.1)
    return Domain("druglib", "en", "patient drug reviews (Druglib.com)", SENTIMENT3, tr, dv, out["test"],
                  DRUGLIB_URL)


def devign(project):
    ds = hf("google/code_x_glue_cc_defect_detection")
    rs = []
    for split in ds:
        d = ds[split]
        for i, (code, target, proj) in enumerate(zip(d["func"], d["target"], d["project"])):
            name = proj if isinstance(proj, str) else d.features["project"].int2str(proj)
            if name.lower() == project.lower():
                rs.append({"id": f"{split}-{i}", "text": code.strip(), "label": str(bool(target))})
    tr, dv, te = three_way(rs)
    return Domain(f"devign_{project.lower()}", "C source code (not natural language)",
                  f"software security ({project})", ["False", "True"], tr, dv, te,
                  "https://huggingface.co/datasets/google/code_x_glue_cc_defect_detection")


TWEET_TOPICS = ["arts_&_culture", "business_&_entrepreneurs", "pop_culture", "daily_life",
                "sports_&_gaming", "science_&_technology"]


def tweet_topic(year):
    # The Hub repo has a loading script, which new versions of "datasets" refuse. Read its JSON-lines files.
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError
    repo = "cardiffnlp/tweet_topic_single"

    def part(split):  # only the test split of the target year is used
        try:
            path = hf_hub_download(repo, f"dataset/split_temporal/{split}.single.json", repo_type="dataset")
        except EntryNotFoundError:  # a split that is not in the repo; a network error stops the pair
            if split.startswith("test"):
                raise
            return []
        recs = common.read_jsonl(path)
        return rows([r["text"] for r in recs], [r["label_name"] for r in recs], split)
    return Domain(f"tweets_{year}", "en", f"tweets {year - 1}-{year}", TWEET_TOPICS, part(f"train_{year}"),
                  part(f"validation_{year}"), part(f"test_{year}"), f"https://huggingface.co/datasets/{repo}")


NG_SIDES = {
    "comp_rec_a": ["comp.graphics", "comp.os.ms-windows.misc", "rec.autos", "rec.motorcycles"],
    "comp_rec_b": ["comp.sys.ibm.pc.hardware", "comp.sys.mac.hardware", "rec.sport.baseball", "rec.sport.hockey"],
    "sci_talk_a": ["sci.crypt", "sci.electronics", "talk.politics.guns", "talk.politics.mideast"],
    "sci_talk_b": ["sci.med", "sci.space", "talk.politics.misc", "talk.religion.misc"],
}


def newsgroups(side):
    ds = hf("SetFit/20_newsgroups")
    groups = set(NG_SIDES[side])

    def part(split):
        d = ds[split]
        keep = [(t, g.split(".")[0]) for t, g in zip(d["text"], d["label_text"]) if g in groups]
        return rows([t for t, _ in keep], [g for _, g in keep], split)
    tr, dv = split_off(part("train"), 0.1)
    tops = sorted({g.split(".")[0] for g in groups})
    return Domain(f"20ng_{side}", "en", "Usenet posts (" + ", ".join(NG_SIDES[side]) + ")", tops, tr, dv,
                  part("test"), "https://huggingface.co/datasets/SetFit/20_newsgroups")


def fin_tweets():
    meta, s = processed("fin_tweets_sentiment")
    m = {"Bearish": "negative", "Bullish": "positive", "Neutral": "neutral"}

    def part(split):
        return [dict(r, label=m[r["label"]]) for r in s[split]]
    return Domain("fin_tweets", "en", "financial news tweets", SENTIMENT3, part("train"), part("dev"),
                  part("test"), meta.get("source_url"))


def phrasebank():
    from huggingface_hub import hf_hub_download, list_repo_files
    repo = "takala/financial_phrasebank"
    zips = [f for f in list_repo_files(repo, repo_type="dataset") if f.lower().endswith(".zip")]
    if not zips:
        raise RuntimeError(f"no zip file in {repo}")
    path = hf_hub_download(repo, zips[0], repo_type="dataset")
    with zipfile.ZipFile(path) as z:
        member = next(n for n in z.namelist() if "75agree" in n.lower())
        lines = z.read(member).decode("latin-1").splitlines()
    pairs = [ln.rsplit("@", 1) for ln in lines if "@" in ln]
    rs = rows([p[0] for p in pairs], [p[1].strip() for p in pairs], "all")
    rs = [r for r in rs if r["label"] in SENTIMENT3]
    tr, dv, te = three_way(rs, dev=0.1, test=0.2)
    return Domain("phrasebank", "en", "financial news sentences (PhraseBank, 75 % agreement)", SENTIMENT3, tr, dv,
                  te, f"https://huggingface.co/datasets/{repo}")


# ------------------------------------------------------------------ domains of stage C

AMAZON_REPO = "datasets/McAuley-Lab/Amazon-Reviews-2023/raw/review_categories"
AMAZON_LINES = 200000  # lines read from the start of each category file (PROTOCOL item 16 f)
_amazon_cats = []


def amazon_categories():
    """The 8 largest review categories of Amazon Reviews 2023 by file size, largest first ("Unknown" left out)."""
    if not _amazon_cats:
        from huggingface_hub import HfFileSystem
        files = [f for f in HfFileSystem().ls(AMAZON_REPO, detail=True) if f["name"].endswith(".jsonl")]
        files = [f for f in files if not f["name"].split("/")[-1].startswith("Unknown")]
        files.sort(key=lambda f: -f["size"])
        _amazon_cats.extend(f["name"].split("/")[-1][:-6] for f in files[:8])
        print("Amazon categories by size:", ", ".join(_amazon_cats), flush=True)
    return _amazon_cats


def stars5(r):
    r = int(round(float(r)))
    return "negative" if r <= 2 else ("neutral" if r == 3 else "positive")


def amazon(rank):
    """Category of size rank 1-8: title + text, stars 1-2 negative, 3 neutral, 4-5 positive."""
    from huggingface_hub import HfFileSystem
    cat = amazon_categories()[rank - 1]
    texts, labels = [], []
    with HfFileSystem().open(f"{AMAZON_REPO}/{cat}.jsonl", "rb", block_size=2 ** 22) as f:
        for i, line in enumerate(f):
            if i >= AMAZON_LINES:
                break
            r = json.loads(line)
            texts.append(". ".join(x for x in (str(r.get("title") or "").strip(), str(r.get("text") or "").strip()) if x))
            labels.append(stars5(r["rating"]))
    rs = rows(texts, labels, cat)
    seen, uniq = set(), []
    for r in rs:  # the same text twice in one category would leak from train into test
        if r["text"] not in seen:
            seen.add(r["text"])
            uniq.append(r)
    tr, dv, te = three_way(sample(uniq, 30000))
    return Domain(f"amazon_{cat.lower()}", "en", f"Amazon reviews: {cat}", SENTIMENT3, tr, dv, te,
                  "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023")


def _read_table(path):
    import pandas as pd
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    if path.endswith(".jsonl") or path.endswith(".json"):
        return pd.read_json(path, lines=True)
    return pd.read_csv(path, sep="\t" if path.endswith(".tsv") else ",")


def allegro():
    """Allegro reviews (KLEJ): stars 1-2 negative, 4-5 positive, 3 left out."""
    from huggingface_hub import hf_hub_download, list_repo_files
    repo = "allegro/klej-allegro-reviews"
    files = [f for f in list_repo_files(repo, repo_type="dataset") if f.split(".")[-1] in ("parquet", "csv", "tsv", "jsonl")]
    parts = {}
    for f in files:
        low = f.lower().split("/")[-1]
        split = "train" if "train" in low else ("dev" if ("dev" in low or "valid" in low) else ("test" if "test" in low else None))
        if split:
            df = _read_table(hf_hub_download(repo, f, repo_type="dataset"))
            parts.setdefault(split, []).append(df)
    import pandas as pd
    out = {}
    for split, dfs in parts.items():
        df = pd.concat(dfs)
        if "rating" not in df or df["rating"].isna().all():
            continue  # a test split without labels
        df = df[df["rating"].round() != 3]
        out[split] = rows(df["text"], ["negative" if r <= 2.5 else "positive" for r in df["rating"]], split)
    if "train" not in out:
        raise RuntimeError(f"no labelled training data in {repo}: {files}")
    if "test" not in out:
        out["train"], out["test"] = split_off(out["train"], 0.1)
    if "dev" not in out:
        out["train"], out["dev"] = split_off(out["train"], 0.1)
    return Domain("allegro", "pl", "e-commerce reviews (Allegro)", ["negative", "positive"], out["train"],
                  out["dev"], out["test"], f"https://huggingface.co/datasets/{repo}")


def polemo_in_binary():
    """PolEmo 2.0-IN: minus_m negative, plus_m positive, the other labels left out."""
    meta, s = processed("polemo2_in")
    m = {"__label__meta_minus_m": "negative", "__label__meta_plus_m": "positive"}

    def part(split):
        return [dict(r, label=m[r["label"]]) for r in s[split] if r["label"] in m]
    return Domain("polemo_in_bin", "pl", "medicine and hotel reviews (PolEmo 2.0-IN)", ["negative", "positive"],
                  part("train"), part("dev"), part("test"), meta.get("source_url"))


# pair id -> (stage, side A, side B, both directions?)
PAIRS = {
    "reviews_en": ("B", imdb, yelp, True),
    "reviews_pl": ("B", polemo_in, polemo_out, False),
    "drugs": ("B", drugs_com, druglib, True),
    "devign": ("B", lambda: devign("FFmpeg"), lambda: devign("qemu"), True),
    "tweet_time": ("B", lambda: tweet_topic(2020), lambda: tweet_topic(2021), False),
    "ng_comp_rec": ("B", lambda: newsgroups("comp_rec_a"), lambda: newsgroups("comp_rec_b"), True),
    "finance": ("B", fin_tweets, phrasebank, True),
    "amazon_r12": ("C", lambda: amazon(1), lambda: amazon(2), True),
    "amazon_r34": ("C", lambda: amazon(3), lambda: amazon(4), True),
    "amazon_r56": ("C", lambda: amazon(5), lambda: amazon(6), True),
    "amazon_r78": ("C", lambda: amazon(7), lambda: amazon(8), True),
    "reviews_pl_shop": ("C", allegro, polemo_in_binary, True),
    "ng_sci_talk": ("C", lambda: newsgroups("sci_talk_a"), lambda: newsgroups("sci_talk_b"), True),
}


# ------------------------------------------------------------------ writing

def shift_name(pair, src, tgt):
    return f"{pair}__{src.name}__to__{tgt.name}"


def write_shift(pair, stage, src, tgt, out_root=OUT):
    if set(src.label_names) != set(tgt.label_names):
        raise ValueError(f"{pair}: label sets differ: {src.label_names} vs {tgt.label_names}")
    known = {r["text"] for r in src.train} | {r["text"] for r in src.dev}
    train = sample(src.train, CAPS["train"])
    dev = sample(src.dev, CAPS["dev"])
    test = sample([r for r in tgt.test if r["text"] not in known], CAPS["test"])
    test_in = sample([r for r in src.test if r["text"] not in known], CAPS["test"])
    for split, rs in (("train", train), ("dev", dev), ("test", test), ("test_in", test_in)):
        if not rs:
            raise ValueError(f"{pair}: {split} is empty")
    labels = sorted({r["label"] for r in train})
    if len(labels) < 2:
        raise ValueError(f"{pair}: fewer than two labels in train")
    name = shift_name(pair, src, tgt)
    folder = os.path.join(out_root, name)
    for split, rs in (("train", train), ("dev", dev), ("test", test), ("test_in", test_in)):
        common.write_jsonl(os.path.join(folder, f"{split}.jsonl"), rs)
    meta = {
        "name": name, "pair": pair, "stage": stage, "source": src.name, "target": tgt.name,
        "language": src.language, "domain": f"{src.domain} -> {tgt.domain}",
        "task": "single-label text classification under a natural domain shift",
        "n_classes": len(src.label_names), "label_names": list(src.label_names),
        "source_url": src.source, "target_url": tgt.source,
        "n_train": len(train), "n_dev": len(dev), "n_test": len(test), "n_test_in": len(test_in),
        "notes": "PROTOCOL item 16. test = target domain (level 0); test_in = source domain (level -1).",
    }
    with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return meta


def build(pairs, out_root=OUT):
    ok, failed = [], []
    for pair in pairs:
        stage, fa, fb, both = PAIRS[pair]
        done = os.path.join(out_root, f"{pair}.done")
        if os.path.isfile(done):
            print(f"{pair}: already built (delete {done} to build it again)", flush=True)
            continue
        try:
            a, b = fa(), fb()
            dirs = [(a, b), (b, a)] if both else [(a, b)]
            for src, tgt in dirs:
                m = write_shift(pair, stage, src, tgt, out_root)
                ok.append(m["name"])
                print(f"{m['name']}: train={m['n_train']} dev={m['n_dev']} test(target)={m['n_test']} "
                      f"test_in={m['n_test_in']} classes={m['n_classes']}", flush=True)
            with open(done, "w", encoding="utf-8") as f:
                f.write("\n".join(shift_name(pair, s_, t_) for s_, t_ in dirs) + "\n")
        except Exception as exc:  # report and go on with the other pairs
            failed.append(pair)
            print(f"ERROR {pair}: {type(exc).__name__}: {exc}", flush=True)
    print(f"Shift datasets: {len(ok)} written, {len(failed)} pairs failed {failed}", flush=True)
    return ok, failed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", default="B")
    ap.add_argument("--only", default=None, help="comma-separated pair ids")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    pairs = [p for p, v in PAIRS.items() if v[0] <= a.stage] if not a.only else a.only.split(",")
    if a.list:
        for p in pairs:
            print(p, PAIRS[p][0], "both directions" if PAIRS[p][3] else "one direction")
        return 0
    _, failed = build(pairs)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
