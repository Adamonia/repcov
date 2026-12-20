"""Stage D: check the candidate shift datasets before the protocol is written.
Prints repo files (loading scripts?), splits, columns and label counts per domain.
Output: logs/stage_d_probe.txt. Network and CPU only."""
import sys, collections, traceback
from huggingface_hub import list_repo_files
from datasets import load_dataset

OUT = open("logs/stage_d_probe.txt", "w", encoding="utf-8")
def say(*a):
    print(*a); print(*a, file=OUT); OUT.flush()

CANDIDATES = [  # (id, config)
    ("ucirvine/sms_spam", None), ("SetFit/enron_spam", None),
    ("OxAISH-AL-LLM/wiki_toxic", None), ("SetFit/toxic_conversations", None),
    ("cardiffnlp/tweet_eval", "hate"), ("ucberkeley-dlab/measuring-hate-speech", None),
    ("nyu-mll/multi_nli", None),
    ("cardiffnlp/tweet_eval", "sentiment"), ("sealuzh/app_reviews", None),
    ("fancyzhx/ag_news", None), ("heegyu/news-category-dataset", None),
]
LABEL_GUESS = ("label", "labels", "star", "category", "hatespeech", "is_sarcastic")

for rid, cfg in CANDIDATES:
    say(f"\n===== {rid} {cfg or ''}")
    try:
        files = list_repo_files(rid, repo_type="dataset")
        scripts = [f for f in files if f.endswith(".py")]
        say("files:", len(files), "| scripts:", scripts or "none", "| data:", [f for f in files if f.endswith((".parquet", ".json", ".jsonl", ".csv"))][:6])
        ds = load_dataset(rid, cfg) if cfg else load_dataset(rid)
        for split, d in ds.items():
            say(f"split {split}: {len(d)} rows, columns {d.column_names}")
            for col in d.column_names:
                if col in LABEL_GUESS or col in ("genre", "platform"):
                    c = collections.Counter(d[col])
                    say(f"  {col}: {len(c)} values; top {c.most_common(15)}")
            if rid == "heegyu/news-category-dataset" and "date" in d.column_names:
                years = collections.Counter(str(x)[:4] for x in d["date"])
                say("  years:", sorted(years.items()))
                for cat in ("WORLD NEWS", "SPORTS", "BUSINESS", "TECH", "SCIENCE"):
                    say(f"  {cat} by year:", sorted(collections.Counter(str(x["date"])[:4] for x in d if x["category"] == cat).items()))
            if rid == "nyu-mll/multi_nli" and "genre" in d.column_names:
                gl = collections.Counter(zip(d["genre"], d["label"]))
                say("  genre x label:", sorted(gl.items()))
            if rid == "ucberkeley-dlab/measuring-hate-speech":
                import pandas as pd
                df = d.to_pandas()
                g = df.groupby("comment_id").agg(score=("hate_speech_score", "first"), platform=("platform", "first"))
                say("  unique comments:", len(g), "| hate (score>0.5) by platform:",
                    g.assign(h=g.score > 0.5).groupby("platform").h.agg(["count", "sum"]).to_dict())
        if rid == "ucberkeley-dlab/measuring-hate-speech":
            try:
                say("binary config:", {k: len(v) for k, v in load_dataset(rid, "binary").items()})
            except Exception as e:
                say("binary config: no (", type(e).__name__, ")")
    except Exception as e:
        say("FAILED:", type(e).__name__, str(e)[:300])
say("\nDONE")
