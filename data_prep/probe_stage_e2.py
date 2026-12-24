"""Stage E: check candidate shift datasets before the protocol is written.

Streams the first rows of each candidate (no training, small downloads) and searches the Hub for
alternatives. Output: logs/stage_e_probe2.txt.
"""
import collections
import itertools
import sys

from datasets import get_dataset_config_names, load_dataset
from huggingface_hub import HfApi

OUT = open("logs/stage_e_probe2.txt", "w", encoding="utf-8")
N = 800
API = HfApi()

CANDIDATES = [
    ("tasksource/subjectivity", None), ("AIWizards/clef2025_checkthat_task1_subjectivity", None), ("GroNLP/clef2023_subjectivity", None),
    ("jeferal/the_guardian_news", None), ("QCRI/HumAID-events", None), ("QCRI/CrisisBench-english", None), ("QCRI/CrisisMMD", None),
    ("PrathameshAttribute/steam", None), ("rexarski/Steam_Reviews_980k", None), ("SebastianHops/steam-reviews-english", None),
    ("vngclinh/goodreads-reviews", None), ("AlliteraryAlligator/goodreads-reviews", None), ("Dricz/515k-Hotel-Reviews-In-Europe", None),
    ("natural-lang-processing/sexismreddit", None), ("tum-nlp/sexism-socialmedia-balanced", None), ("bhavberi/Sexism-Prediction", None),
    ("surrey-nlp/Cyberbullying-Detection-CB1", None), ("surrey-nlp/Cyberbullying-Detection-CB2", None),
    ("pszemraj/goodreads-bookgenres", None), ("adrienheymans/imdb-movie-genres", None),
    ("river-martin/web-of-science-with-label-texts", None), ("HDLTex/web_of_science", None), ("curaihealth/medical_questions_pairs", None),
    ("pietrolesci/nli_fever", None), ("tals/vitaminc", None), ("tdiggelm/climate_fever", None), ("copenlu/fever_gold_evidence", None),
    ("ic-fspml/stock_news_sentiment", None), ("emad12/stock_tweets_sentiment", None), ("zeroshot/twitter-financial-news-sentiment", None),
    ("mediabiasgroup/mbib-base", None), ("Ateeqq/AI-and-Human-Generated-Text", None), ("dmitva/human_ai_generated_text", None),
    ("tasksource/figlang2020-sarcasm", None), ("marcbishara/sarcasm-on-reddit", None), ("tasksource/offensive-humor", None),
    ("jakartaresearch/semeval-absa", None), ("tomaarsen/setfit-absa-semeval-laptops", None), ("tomaarsen/setfit-absa-semeval-restaurants", None),
    ("Yova/SmallCap", None), ("stanfordnlp/sentiment140", None), ("SetFit/toxic_conversations", None), ("mteb/toxic_conversations_50k", None),
    ("clarin-pl/multiwiki_90k", None), ("clarin-pl/polemo2-official", None), ("allegro/klej-dyk", None), ("sdadas/ppc", None), ("allegro/klej-psc", None),
    ("legacy-datasets/banking77", None), ("clinc/clinc_oos", "plus"), ("AmazonScience/massive", "en-US"), ("mteb/mtop_domain", "en"),
    ("llm-wizard/dolly", None), ("argilla/news-summary", None), ("PolyAI/minds14", None), ("nyu-mll/glue", "wnli"),
    ("rcds/swiss_judgment_prediction", None), ("lukesjordan/worldbank-project-documents", None), ("ucirvine/reuters21578", None),
    ("Tobius/ag", None), ("mteb/poem_sentiment", None), ("google-research-datasets/poem_sentiment", None), ("cardiffnlp/tweet_topic_single", None),
    ("sms", None), ("PritRai75/youtube-spam-collection-audited", None), ("Deysi/spam-detection-dataset", None),
]
SEARCH = ["humaid", "crisis", "semeval 2014", "aspect sentiment", "meld emotion", "dailydialog", "climate fever", "scifact", "healthver",
          "youtube comments", "reddit sentiment", "movie genres", "ai human essays", "machine generated text", "steam", "cr reviews",
          "tweets covid sentiment", "question similarity", "persuasive", "hate speech polish", "wikipedia attack", "spoiler"]


def say(*a):
    line = " ".join(str(x) for x in a)
    print(line.encode("ascii", "replace").decode(), flush=True)
    OUT.write(line + "\n")
    OUT.flush()


def stream(rid, cfg, **kw):
    a = (rid, cfg) if cfg else (rid,)
    return load_dataset(*a, streaming=True, **kw)


def short(v):
    s = str(v).replace("\n", " ")
    return s[:110]


def show(rid, cfg):
    say(f"\n===== {rid} {cfg or ''}")
    ds, err = None, None
    for kw in ({}, {"revision": "refs/convert/parquet"}):
        try:
            ds = stream(rid, cfg, **kw)
            next(iter(next(iter(ds.values()))))
            say("loaded", kw or "main")
            break
        except Exception as e:
            err, ds = e, None
    if ds is None:
        say("FAILED:", type(err).__name__, short(err))
        try:
            say("configs:", get_dataset_config_names(rid)[:12])
        except Exception as e:
            say("configs: no", type(e).__name__)
        return
    for split, d in ds.items():
        info = getattr(d.info, "splits", None)
        n = info[split].num_examples if info and split in info else "?"
        rs = list(itertools.islice(d.shuffle(seed=0, buffer_size=1500), N))
        say(f"split {split}: total {n}, sample {len(rs)}, columns {list(rs[0])}")
        for col in rs[0]:
            vals = [r[col] for r in rs]
            if all(isinstance(v, (int, float, str, bool)) or v is None for v in vals):
                c = collections.Counter(vals)
                if len(c) <= 45:
                    names = getattr(d.features[col], "names", None) if d.features else None
                    say(f"  {col}: {c.most_common(15)}", f"names {names}" if names else "")
                    continue
                if isinstance(vals[0], str):
                    ln = sorted(len(str(v).split()) for v in vals)
                    say(f"  {col}: text, median words {ln[len(ln) // 2]}, unique {len(c)}, e.g. {[short(v) for v in vals[:2]]}")
            else:
                say(f"  {col}: {type(vals[0]).__name__}, e.g. {short(vals[0])}")


def main():
    for rid, cfg in CANDIDATES:
        try:
            show(rid, cfg)
        except Exception as e:
            say("FAILED:", type(e).__name__, short(e))
    for part in ("finance", "medicine", "open_qa", "reddit_eli5", "wiki_csai"):
        try:
            d = load_dataset("json", data_files=f"hf://datasets/Hello-SimpleAI/HC3/{part}.jsonl", streaming=True)["train"]
            r = list(itertools.islice(d, 400))
            say("HC3", part, len(r), list(r[0]), "answers:", sum(len(x["human_answers"]) for x in r), sum(len(x["chatgpt_answers"]) for x in r))
        except Exception as e:
            say("HC3", part, "failed", type(e).__name__, short(e))
    for q in SEARCH:
        try:
            r = API.list_datasets(search=q, sort="downloads", limit=8)
            say(f"\nsearch '{q}':", [(d.id, d.downloads) for d in r])
        except Exception as e:
            say(f"search '{q}' failed", type(e).__name__, short(e))
    say("\nDONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
