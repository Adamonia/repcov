"""Stage E: check candidate shift datasets before the protocol is written.

Streams the first rows of each candidate (no training, small downloads) and searches the Hub for
alternatives. Output: logs/stage_e_probe.txt.
"""
import collections
import itertools
import sys

from datasets import get_dataset_config_names, load_dataset
from huggingface_hub import HfApi

OUT = open("logs/stage_e_probe.txt", "w", encoding="utf-8")
N = 1500
API = HfApi()

CANDIDATES = [
    ("nyu-mll/glue", "qqp"), ("nyu-mll/glue", "mrpc"), ("google-research-datasets/paws", "labeled_final"),
    ("stanfordnlp/snli", None), ("yangwang825/sick", None), ("RobZamp/sick", None), ("maximedb/sick_nl", None),
    ("allenai/scitail", "tsv_format"), ("nyu-mll/glue", "qnli"), ("nyu-mll/glue", "rte"), ("facebook/anli", None),
    ("dair-ai/emotion", "split"), ("google-research-datasets/go_emotions", "simplified"),
    ("eusip/silicone", "dyda_e"), ("eusip/silicone", "meld_e"), ("eusip/silicone", "iemocap"),
    ("SetFit/subj", None), ("GroNLP/ik-nlp-22_pestyle", None), ("mediabiasgroup/BABE", None),
    ("SetFit/bbc-news", None), ("AyoubChLin/CNN_News_Articles_2011-2022", None), ("okite97/news-data", None),
    ("community-datasets/yahoo_answers_topics", None), ("valurank/News_Articles_Categorization", None),
    ("allenai/csabstruct", None), ("allenai/scicite", None), ("hrithikpiyush/acl-arc", None),
    ("cardiffnlp/tweet_eval", "irony"), ("raquiba/Sarcasm_News_Headline", None),
    ("GonzaloA/fake_news", None), ("nanyy1025/covid_fake_news", None), ("ucsbnlp/liar", None),
    ("cardiffnlp/tweet_eval", "offensive"), ("tdavidson/hate_speech_offensive", None),
    ("odegiber/hate_speech18", None), ("Hate-speech-CNERG/hatexplain", None), ("SetFit/ethos_binary", None),
    ("marksverdhei/clickbait_title_classification", None), ("christinacdl/clickbait_detection_dataset", None),
    ("Hello-SimpleAI/HC3", "finance"), ("Hello-SimpleAI/HC3", "medicine"), ("Hello-SimpleAI/HC3", "reddit_eli5"),
    ("bstee615/bigvul", None), ("bstee615/diversevul", None), ("claudios/D2A", None),
    ("QCRI/HumAID-all", None), ("QCRI/HumAID-event-type", None),
    ("osanseviero/twitter-airline-sentiment", None), ("argilla/tripadvisor-hotel-reviews", None),
    ("stanfordnlp/sst2", None), ("SetFit/SentEval-CR", None), ("SetFit/tweet_sentiment_extraction", None),
    ("ibm-research/claim_stance", None), ("ibm-research/argument_quality_ranking_30k", None),
    ("deepset/prompt-injections", None), ("jackhhao/jailbreak-classification", None),
    ("zefang-liu/phishing-email-dataset", None), ("ealvaradob/phishing-dataset", None),
    ("jakartaresearch/semeval-absa", "laptop"), ("jakartaresearch/semeval-absa", "restaurant"),
    ("CreativeLang/ColBERT_Humor_Detection", None), ("CreativeLang/SARC_Sarcasm", None),
    ("SetFit/insincere-questions", None), ("lmsys/toxic-chat", "toxicchat0124"),
    ("allegro/klej-cdsc-e", None), ("allegro/klej-cbd", None), ("allegro/klej-psc", None),
    ("PolyAI/banking77", None), ("coastalcph/lex_glue", "unfair_tos"), ("zeroshot/twitter-financial-news-topic", None),
]
SEARCH = ["steam reviews", "goodreads", "hotel reviews", "airline reviews", "restaurant reviews", "steam game sentiment",
          "sick nli", "sarcasm", "clickbait", "fake news", "subjectivity", "media bias", "wiki neutrality", "news category",
          "bbc news", "guardian news", "crisis tweets", "disaster tweets", "suggestion mining", "stance", "claim detection",
          "vulnerability detection", "github issues classification", "bug report", "movie genre", "book genre",
          "web of science", "arxiv classification", "citation intent", "emotion dialogue", "cyberbullying", "sexism",
          "youtube spam", "phishing", "ai generated text", "deceptive reviews", "polish sentiment", "polish hate",
          "medical question intent", "paraphrase", "duplicate questions", "discourse", "dialogue act", "humor",
          "covid sentiment", "stock sentiment", "commit classification", "language proficiency", "legal area", "argument mining"]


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
        rs = list(itertools.islice(d.shuffle(seed=0, buffer_size=3000), N))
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
