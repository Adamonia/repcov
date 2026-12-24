"""New domain pairs for the confirmation of the shift result (PROTOCOL item 19).

24 pairs from sources that no earlier pair uses; each source is used in one pair only. Same caps, splits and
deduplication as data_prep/shifts.py. A label is kept only if both sides have at least MIN_TRAIN training and
MIN_TEST test texts for it. If a pair cannot be built, the next reserve pair takes its place (fixed order).

    python data_prep\\shifts_e.py --out data\\shift_e
"""
import argparse
import collections
import itertools
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import shifts as S  # noqa: E402
from shifts import NLI, SENTIMENT3, Domain, _big, _three, clean, hf, processed, rows, split_off, three_way  # noqa: E402

OUT = os.path.join(S.ROOT, "data", "shift_e")
MIN_TRAIN, MIN_TEST, N_PAIRS, SEED = 50, 10, 24, 42
PARQUET = "refs/convert/parquet"
URL = "https://huggingface.co/datasets/"


# ------------------------------------------------------------------ helpers

def names_of(ds, col):
    return ds.features[col].names


def dom(name, domain, labels, parts, rid):
    return Domain(name, "en", domain, list(labels), parts[0], parts[1], parts[2], URL + rid if "/" in rid else rid)


def two_way(train, test):
    """Official train and test split: development data come from the training split."""
    tr, dv = split_off(_big(train), 0.1)
    return tr, dv, test


def load_config(rid, config, **kw):
    from datasets import load_dataset
    return load_dataset(rid, config, **kw)


def head(rid, n, config=None, split="train", buffer=50000, **kw):
    """The first n rows of a shuffled stream, for sources that are too large to load."""
    from datasets import load_dataset
    a = (rid, config) if config else (rid,)
    d = load_dataset(*a, split=split, streaming=True, **kw)
    return list(itertools.islice(d.shuffle(seed=SEED, buffer_size=buffer), n))


def pair_text(a, b):
    return [clean(x) + " \n " + clean(y) for x, y in zip(a, b)]


def rows2(texts, labels, prefix):
    """As rows(), but keeps the line break between two sentences."""
    return [{"id": f"{prefix}-{i}", "text": t.strip(), "label": str(y)}
            for i, (t, y) in enumerate(zip(texts, labels)) if t.strip() and y is not None]


def by_group(items):
    """items: (group, text, label). Texts of one group stay in one split (80/10/10)."""
    groups = sorted({g for g, _, _ in items})
    random.Random(SEED).shuffle(groups)
    n = len(groups)
    cut = {g: (2 if i < n * 0.1 else 1 if i < n * 0.2 else 0) for i, g in enumerate(groups)}
    out = [[], [], []]
    for i, (g, t, y) in enumerate(items):
        out[cut[g]].append({"id": f"g-{i}", "text": t, "label": y})
    return out


def keep_common(a, b):
    """Drop labels that are too rare on one side; both sides then have the same label set."""
    def ok(d, y):
        return (sum(r["label"] == y for r in d.train) >= MIN_TRAIN) and (sum(r["label"] == y for r in d.test) >= MIN_TEST)
    labels = [y for y in a.label_names if y in b.label_names and ok(a, y) and ok(b, y)]
    if len(labels) < 2:
        raise ValueError(f"fewer than two common labels: {labels}")
    for d in (a, b):
        d.label_names = labels
        d.train, d.dev, d.test = ([r for r in x if r["label"] in labels] for x in (d.train, d.dev, d.test))
    return a, b


# ------------------------------------------------------------------ sources

NEWS = ["business", "entertainment", "health", "politics", "science", "sport", "tech"]


def bbc():
    d = hf("SetFit/bbc-news")
    p = lambda s: rows(d[s]["text"], d[s]["label_text"], f"bbc-{s}")
    return dom("bbc", "news (BBC)", NEWS, two_way(p("train"), p("test")), "SetFit/bbc-news")


def arise():
    d = hf("okite97/news-data")
    p = lambda s: rows([f"{t}. {x}" for t, x in zip(d[s]["Title"], d[s]["Excerpt"])],
                       ["sport" if c == "sports" else c for c in d[s]["Category"]], f"arise-{s}")
    return dom("arise", "news (Arise News, Nigeria)", NEWS, two_way(p("train"), p("test")), "okite97/news-data")


def cnn():
    d = hf("AyoubChLin/CNN_News_Articles_2011-2022")
    n = names_of(d["train"], "label")
    p = lambda s: rows(d[s]["text"], [n[y] for y in d[s]["label"]], f"cnn-{s}")
    return dom("cnn", "news (CNN)", NEWS, two_way(p("train"), p("test")), "AyoubChLin/CNN_News_Articles_2011-2022")


def guardian():
    m = {"Business": "business", "Film": "entertainment", "Music": "entertainment", "Politics": "politics", "Sport": "sport"}
    d = hf("jeferal/the_guardian_news")
    p = lambda s: rows([f"{t}. {b}" for t, b in zip(d[s]["title"], d[s]["body"])], [m.get(c) for c in d[s]["section"]],
                       f"guardian-{s}")
    parts = two_way(p("train"), p("test")) if "test" in d else _three(p("train"))
    return dom("guardian", "news (The Guardian)", NEWS, parts, "jeferal/the_guardian_news")


def yahoo():
    m = {"Science & Mathematics": "science", "Health": "health", "Computers & Internet": "tech", "Sports": "sport",
         "Business & Finance": "business", "Entertainment & Music": "entertainment", "Politics & Government": "politics"}
    rid = "community-datasets/yahoo_answers_topics"
    d = hf(rid)
    n = names_of(d["train"], "topic")
    p = lambda s, k: (lambda x: rows([f"{a} {b}" for a, b in zip(x["question_title"], x["question_content"])],
                                     [m.get(n[y]) for y in x["topic"]], f"yahoo-{s}"))(
                                         d[s].shuffle(seed=SEED).select(range(min(k, len(d[s])))))
    return dom("yahoo", "questions of web users (Yahoo Answers)", NEWS, two_way(p("train", 60000), p("test", 12000)), rid)


def valurank():
    rid = "valurank/News_Articles_Categorization"
    d = hf(rid)["train"]
    m = {"science": "science", "Entertainment": "entertainment", "Sports": "sport", "Health": "health",
         "Business": "business", "Politics": "politics", "Tech": "tech"}
    return dom("news_articles", "news articles", NEWS, _three(rows(d["Text"], [m.get(c) for c in d["Category"]], "val")), rid)


ABS = ["background", "objective", "method", "result"]


def csabstruct():
    d = hf("allenai/csabstruct", revision=PARQUET)
    f = d["train"].features["labels"]
    n = getattr(f, "feature", f).names

    def p(s):
        t, y = [], []
        for ss, ll in zip(d[s]["sentences"], d[s]["labels"]):
            t += ss
            y += [n[k] if n[k] in ABS else None for k in ll]
        return rows(t, y, f"csabs-{s}")
    return dom("cs_abstracts", "sentences of computer-science abstracts", ABS,
               (p("train"), p("validation"), p("test")), "allenai/csabstruct")


def pubmed_rct():
    m = {"BACKGROUND": "background", "OBJECTIVE": "objective", "METHODS": "method", "RESULTS": "result"}
    _, sp = processed("pubmed20k_rct")
    p = lambda s: rows([r["text"] for r in sp[s]], [m.get(r["label"]) for r in sp[s]], f"rct-{s}")
    return dom("pubmed_rct", "sentences of medical abstracts", ABS, (p("train"), p("dev"), p("test")),
               "https://github.com/Franck-Dernoncourt/pubmed-rct")


IRONY = ["not ironic", "ironic"]


def irony_tweets():
    d = load_config("cardiffnlp/tweet_eval", "irony")
    p = lambda s: rows(d[s]["text"], [IRONY[y] for y in d[s]["label"]], f"irony-{s}")
    return dom("tweets_irony", "tweets (irony)", IRONY, (p("train"), p("validation"), p("test")), "cardiffnlp/tweet_eval")


def sarcasm_headlines():  # the test file repeats training headlines, so only the training file is split
    rid = "raquiba/Sarcasm_News_Headline"
    d = hf(rid)["train"]
    return dom("headlines", "news headlines (satire or news)", IRONY,
               _three(rows(d["headline"], [IRONY[y] for y in d["is_sarcastic"]], "headline")), rid)


FAKE = ["real", "fake"]


def fake_articles():
    rid = "GonzaloA/fake_news"
    d = hf(rid)
    # The real articles of this source come from Reuters and carry its mark; this fixes the meaning of the label.
    share = {y: sum("(Reuters)" in str(t) for t, z in zip(d["train"]["text"], d["train"]["label"]) if z == y) for y in (0, 1)}
    real = max(share, key=share.get)
    p = lambda s: rows([f"{a}. {b}" for a, b in zip(d[s]["title"], d[s]["text"])],
                       ["real" if y == real else "fake" for y in d[s]["label"]], f"fake-{s}")
    return dom("news_fake", "political news articles", FAKE, (_big(p("train")), p("validation"), p("test")), rid)


def fake_covid():
    rid = "nanyy1025/covid_fake_news"
    d = hf(rid)
    p = lambda s: rows(d[s]["tweet"], d[s]["label"], f"covid-{s}")
    return dom("covid_posts", "posts about COVID-19", FAKE, (p("train"), p("validation"), p("test")), rid)


OFF = ["not offensive", "offensive"]


def olid():
    d = load_config("cardiffnlp/tweet_eval", "offensive")
    p = lambda s: rows(d[s]["text"], [OFF[y] for y in d[s]["label"]], f"olid-{s}")
    return dom("tweets_olid", "tweets (OLID)", OFF, (p("train"), p("validation"), p("test")), "cardiffnlp/tweet_eval")


def davidson():
    rid = "tdavidson/hate_speech_offensive"
    d = hf(rid)["train"]
    return dom("tweets_slang", "tweets selected with a hate lexicon", OFF,
               _three(rows(d["tweet"], [OFF[int(y != 2)] for y in d["class"]], "davidson")), rid)


HATE = ["no hate", "hate"]


def stormfront():
    rid = "odegiber/hate_speech18"
    d = hf(rid, revision=PARQUET)["train"]
    n = names_of(d, "label")
    m = {"noHate": "no hate", "hate": "hate"}
    return dom("forum_hate", "sentences of a web forum", HATE,
               _three(rows(d["text"], [m.get(n[y]) for y in d["label"]], "forum")), rid)


def hatexplain():
    rid = "Hate-speech-CNERG/hatexplain"
    d = hf(rid, revision=PARQUET)

    def lab(a):  # 0 hate speech, 1 normal, 2 offensive: majority of three; offensive posts are left out
        y, k = collections.Counter(a["label"]).most_common(1)[0]
        return {0: "hate", 1: "no hate"}.get(y) if k >= 2 else None
    p = lambda s: rows([" ".join(t) for t in d[s]["post_tokens"]], [lab(a) for a in d[s]["annotators"]], f"hx-{s}")
    return dom("gab_twitter", "posts on Gab and Twitter", HATE, (p("train"), p("validation"), p("test")), rid)


INFO = ["not informative", "informative"]
_CRISIS = {}


def crisis(kind):
    rid = "QCRI/CrisisBench-english"
    if not _CRISIS:
        d = hf(rid, revision=PARQUET)
        for s in d:
            _CRISIS[s] = [(str(e).lower(), t, str(c)) for e, t, c in zip(d[s]["event"], d[s]["text"], d[s]["class_label"])]
    rx = {"earthquake": r"earthquake|quake", "storm_flood": r"hurricane|typhoon|cyclone|tornado|flood"}[kind]
    m = {"informative": "informative", "not_informative": "not informative"}
    val = next(s for s in _CRISIS if s not in ("train", "test"))
    p = lambda s: rows([t for e, t, _ in _CRISIS[s] if re.search(rx, e)],
                       [m.get(c) for e, _, c in _CRISIS[s] if re.search(rx, e)], f"crisis-{kind}-{s}")
    return dom(kind, f"tweets about {kind.replace('_', ' and ')}s", INFO, (_big(p("train")), p(val), p("test")), rid)


def airline():
    rid = "osanseviero/twitter-airline-sentiment"
    d = hf(rid)["train"]
    return dom("airline_tweets", "tweets to airlines", SENTIMENT3, _three(rows(d["text"], d["airline_sentiment"], "air")), rid)


def stars(k):
    k = int(k)
    return "negative" if k <= 2 else ("neutral" if k == 3 else "positive")


def tripadvisor():
    rid = "argilla/tripadvisor-hotel-reviews"
    d = hf(rid)["train"]
    return dom("hotels", "hotel reviews (Tripadvisor)", SENTIMENT3,
               _three(rows(d["text"], [stars(p[0]["label"]) for p in d["prediction"]], "hotel")), rid)


SENT2 = ["negative", "positive"]


def sst2():
    d = hf("stanfordnlp/sst2")
    p = lambda s: rows(d[s]["sentence"], [SENT2[y] for y in d[s]["label"]], f"sst-{s}")
    return dom("movie_phrases", "phrases of film reviews (SST-2)", SENT2, two_way(p("train"), p("validation")), "stanfordnlp/sst2")


def customer_reviews():
    d = hf("SetFit/SentEval-CR")
    p = lambda s: rows(d[s]["text"], d[s]["label_text"], f"cr-{s}")
    return dom("products", "sentences of product reviews (CR)", SENT2, two_way(p("train"), p("test")), "SetFit/SentEval-CR")


def steam():
    rid = "SebastianHops/steam-reviews-english"
    r = head(rid, 60000)
    lab = [None if x["voted_up"] is None else SENT2[int(float(x["voted_up"]) > 0.5)] for x in r]
    return dom("games", "game reviews (Steam)", SENT2, _three(rows([x["review"] for x in r], lab, "steam")), rid)


def goodreads():
    rid = "vngclinh/goodreads-reviews"
    r = head(rid, 80000)
    m = {1: "negative", 2: "negative", 4: "positive", 5: "positive"}
    return dom("books", "book reviews (Goodreads)", SENT2,
               _three(rows([x["review_text"] for x in r], [m.get(int(x["rating"])) for x in r], "book")), rid)


AI = ["human", "machine"]


def ai_abstracts():
    rid = "Ateeqq/AI-and-Human-Generated-Text"  # 0 = original abstract, 1 = generated (dataset card)
    d = hf(rid)
    p = lambda s: rows(d[s]["abstract"], [AI[int(y)] for y in d[s]["label"]], f"aiga-{s}")
    return dom("abstracts", "scientific abstracts", AI, two_way(p("train"), p("test")), rid)


def ai_essays():
    rid = "dmitva/human_ai_generated_text"
    r = head(rid, 20000, buffer=20000)
    items = [(x["id"], clean(x[k]), y) for x in r for k, y in (("human_text", "human"), ("ai_text", "machine")) if clean(x[k])]
    return dom("essays", "student essays", AI, by_group(items), rid)


def hc3(part):
    rid = "Hello-SimpleAI/HC3"
    from datasets import load_dataset
    d = load_dataset("json", data_files=f"hf://datasets/{rid}/{part}.jsonl", split="train")
    items = [(clean(q), clean(t), y) for q, h, c in zip(d["question"], d["human_answers"], d["chatgpt_answers"])
             for ts, y in ((h, "human"), (c, "machine")) for t in ts if clean(t)]
    return dom(f"answers_{part}", f"answers to questions about {part}", AI, by_group(items), rid)


SCI = ["computer science", "electrical engineering", "biology"]


def wos():
    rid = "river-martin/web-of-science-with-label-texts"
    m = {"CS": SCI[0], "ECE": SCI[1], "biochemistry": SCI[2]}
    d = hf(rid)
    val = next(s for s in d if s.startswith("val"))
    p = lambda s: rows(d[s]["abstract"], [m.get(x) for x in d[s]["domain"]], f"wos-{s}")
    return dom("wos", "journal abstracts (Web of Science)", SCI, (p("train"), p(val), p("test")), rid)


def arxiv():
    _, sp = processed("arxiv_abstracts_single")

    def m(y):
        a = str(y).split("->")[-1].split(".")[0]
        return {"cs": SCI[0], "eess": SCI[1], "q-bio": SCI[2]}.get(a)
    p = lambda s: rows([r["text"] for r in sp[s]], [m(r["label"]) for r in sp[s]], f"arxiv-{s}")
    return dom("arxiv", "preprint abstracts (arXiv)", SCI, (p("train"), p("dev"), p("test")), "TimSchopf/arxiv_categories")


MED = ["neoplasms", "digestive system diseases", "nervous system diseases", "cardiovascular diseases"]


def med_abstracts():
    _, sp = processed("medical_abstracts")
    p = lambda s: rows([r["text"] for r in sp[s]], [r["label"] if r["label"] in MED else None for r in sp[s]], f"med-{s}")
    return dom("medical_abstracts", "medical abstracts", MED, (p("train"), p("dev"), p("test")), "TimSchopf/medical_abstracts")


def ohsumed():
    m = {"C04": MED[0], "C06": MED[1], "C10": MED[2], "C14": MED[3]}
    _, sp = processed("ohsumed")
    p = lambda s: rows([r["text"] for r in sp[s]], [m.get(r["label"]) for r in sp[s]], f"ohsumed-{s}")
    return dom("ohsumed", "MEDLINE abstracts of 1991 (OHSUMED)", MED, (p("train"), p("dev"), p("test")),
               "https://github.com/yao8839836/text_gcn")


def absa(kind):  # the public test file has no labels, so the labelled part is split; one sentence stays in one split
    rid = f"tomaarsen/setfit-absa-semeval-{kind}"
    d = hf(rid)["train"]
    items = [(t, clean(a) + " \n " + clean(t), y) for a, t, y in zip(d["span"], d["text"], d["label"]) if y in SENTIMENT3]
    return dom(kind, f"sentiment about one aspect, reviews of {kind}", SENTIMENT3, by_group(items), rid)


def stock_news():
    rid = "ic-fspml/stock_news_sentiment"
    d = hf(rid)
    m = lambda y: "neutral" if y == "neutral" else ("positive" if "bullish" in str(y) else "negative" if "bearish" in str(y) else None)
    p = lambda s: _big(rows(d[s]["article_headline"], [m(y) for y in d[s]["label"]], f"stocknews-{s}"))
    parts = two_way(p("train"), p("test")) if "test" in d else three_way(p("train"))
    return dom("stock_headlines", "headlines about companies", SENTIMENT3, parts, rid)


def stock_tweets():
    rid = "emad12/stock_tweets_sentiment"
    d = hf(rid)
    m = {-1: "negative", 0: "neutral", 1: "positive"}
    p = lambda s: _big(rows(d[s]["tweet"], [m.get(int(y)) for y in d[s]["sentiment"]], f"stocktw-{s}"))
    parts = two_way(p("train"), p("test")) if "test" in d else three_way(p("train"))
    return dom("stock_tweets", "tweets about companies", SENTIMENT3, parts, rid)


EMO = ["sadness", "joy", "love", "anger", "fear", "surprise"]


def emotion_tweets():
    d = load_config("dair-ai/emotion", "split")
    n = names_of(d["train"], "label")
    p = lambda s: rows(d[s]["text"], [n[y] for y in d[s]["label"]], f"emo-{s}")
    return dom("tweets_emotion", "tweets (emotion)", EMO, (p("train"), p("validation"), p("test")), "dair-ai/emotion")


def go_emotions():
    rid = "google-research-datasets/go_emotions"
    d = load_config(rid, "simplified")
    f = d["train"].features["labels"]
    n = getattr(f, "feature", f).names
    p = lambda s: rows(d[s]["text"], [n[y[0]] if len(y) == 1 and n[y[0]] in EMO else None for y in d[s]["labels"]], f"goemo-{s}")
    return dom("reddit_emotion", "Reddit comments (GoEmotions)", EMO, (p("train"), p("validation"), p("test")), rid)


SUBJ = ["objective", "subjective"]


def subj_movies():
    d = hf("SetFit/subj")
    p = lambda s: rows(d[s]["text"], d[s]["label_text"], f"subj-{s}")
    return dom("film_texts", "sentences about films", SUBJ, two_way(p("train"), p("test")), "SetFit/subj")


def subj_news():
    rid = "tasksource/subjectivity"
    d = hf(rid)
    r = [(t, {"OBJ": SUBJ[0], "SUBJ": SUBJ[1]}.get(y)) for s in d for t, y in zip(d[s]["Sentence"], d[s]["Label"])]
    return dom("news_sentences", "sentences of news articles", SUBJ, _three(rows([t for t, _ in r], [y for _, y in r], "subjnews")), rid)


SPAM = ["ham", "spam"]


def youtube_spam():
    rid = "PritRai75/youtube-spam-collection-audited"
    d = hf(rid)
    r = [(t, SPAM[int(y)]) for s in d for t, y in zip(d[s]["content"], d[s]["label_corrected"]) if y in (0, 1)]
    return dom("youtube", "comments on music videos", SPAM, _three(rows([t for t, _ in r], [y for _, y in r], "yt")), rid)


def web_spam():
    rid = "Deysi/spam-detection-dataset"
    d = hf(rid)
    p = lambda s: rows(d[s]["text"], ["spam" if y == "spam" else "ham" for y in d[s]["label"]], f"webspam-{s}")
    return dom("web_posts", "web posts and advertisements", SPAM, two_way(p("train"), p("test")), rid)


def nli_rows(d, a, b, lab, prefix):
    keep = [(x, y, lab(z)) for x, y, z in zip(d[a], d[b], d["label"])]
    return rows2(pair_text([k[0] for k in keep], [k[1] for k in keep]), [k[2] for k in keep], prefix)


def snli():
    d = hf("stanfordnlp/snli")
    lab = lambda y: NLI[y] if y in (0, 1, 2) else None
    p = lambda s: nli_rows(d[s], "premise", "hypothesis", lab, f"snli-{s}")
    return dom("snli", "image captions (SNLI)", NLI, (_big(p("train")), p("validation"), p("test")), "stanfordnlp/snli")


def sick():
    d = hf("RobZamp/sick", revision=PARQUET)
    n = names_of(d["train"], "label")
    p = lambda s: nli_rows(d[s], "sentence_A", "sentence_B", lambda y: n[y], f"sick-{s}")
    return dom("sick", "composed sentences (SICK)", NLI, (p("train"), p("validation"), p("test")), "RobZamp/sick")


PARA = ["different", "same meaning"]


def glue_pairs(config, a, b, name, domain):
    d = load_config("nyu-mll/glue", config)
    p = lambda s: nli_rows(d[s], a, b, lambda y: PARA[y] if y in (0, 1) else None, f"{config}-{s}")
    parts = (p("train"), p("validation"), p("test")) if config == "mrpc" else two_way(p("train"), p("validation"))
    return dom(name, domain, PARA, parts, "nyu-mll/glue")


FACT = ["supports", "refutes", "not enough information"]


def fever():
    rid = "pietrolesci/nli_fever"
    d = hf(rid)
    m = {"SUPPORTS": FACT[0], "REFUTES": FACT[1], "NOT ENOUGH INFO": FACT[2]}

    def p(s):
        x = d[s]
        keep = [(a, b, m.get(y)) for a, b, y in zip(x["premise"], x["hypothesis"], x["fever_gold_label"]) if str(b or "").strip()]
        return rows2(pair_text([k[0] for k in keep], [k[1] for k in keep]), [k[2] for k in keep], f"fever-{s}")
    test = "dev" if "dev" in d else next(s for s in d if s != "train")
    return dom("wikipedia_claims", "claims about Wikipedia (FEVER)", FACT, two_way(p("train"), p(test)), rid)


def climate_fever():
    rid = "tdiggelm/climate_fever"
    d = hf(rid)
    d = d[next(iter(d))]
    items = [(c, clean(c) + " \n " + clean(e["evidence"]), FACT[e["evidence_label"]])
             for c, ev in zip(d["claim"], d["evidences"]) for e in ev if e["evidence_label"] in (0, 1, 2)]
    return dom("climate_claims", "claims about the climate", FACT, by_group(items), rid)


ENT = ["entailment", "not entailment"]


def scitail():
    d = load_config("allenai/scitail", "tsv_format")
    p = lambda s: nli_rows(d[s], "premise", "hypothesis", lambda y: ENT[int(y != "entails")], f"scitail-{s}")
    return dom("science_exams", "statements of science exams", ENT, (p("train"), p("validation"), p("test")), "allenai/scitail")


def qnli():
    d = load_config("nyu-mll/glue", "qnli")
    p = lambda s: nli_rows(d[s], "sentence", "question", lambda y: ENT[y] if y in (0, 1) else None, f"qnli-{s}")
    return dom("wiki_questions", "questions about Wikipedia", ENT, two_way(p("train"), p("validation")), "nyu-mll/glue")


def paws():
    d = load_config("google-research-datasets/paws", "labeled_final")
    p = lambda s: nli_rows(d[s], "sentence1", "sentence2", lambda y: PARA[y], f"paws-{s}")
    return dom("wiki_sentences", "sentences of Wikipedia (PAWS)", PARA, (p("train"), p("validation"), p("test")),
               "google-research-datasets/paws")


def medical_questions():
    rid = "curaihealth/medical_questions_pairs"
    d = hf(rid)["train"]
    return dom("medical_questions", "questions of patients", PARA,
               _three(nli_rows(d, "question_1", "question_2", lambda y: PARA[int(y)], "mqp")), rid)


PAIRS = {
    "e_news_bbc_arise": (bbc, arise),
    "e_news_cnn_guardian": (cnn, guardian),
    "e_topics_yahoo_news": (yahoo, valurank),
    "e_abstract_roles": (csabstruct, pubmed_rct),
    "e_irony": (irony_tweets, sarcasm_headlines),
    "e_fake_news": (fake_articles, fake_covid),
    "e_offensive": (olid, davidson),
    "e_hate_forum": (stormfront, hatexplain),
    "e_crisis": (lambda: crisis("earthquake"), lambda: crisis("storm_flood")),
    "e_travel": (airline, tripadvisor),
    "e_films_products": (sst2, customer_reviews),
    "e_games_books": (steam, goodreads),
    "e_ai_abstracts_essays": (ai_abstracts, ai_essays),
    "e_ai_finance_medicine": (lambda: hc3("finance"), lambda: hc3("medicine")),
    "e_science_fields": (wos, arxiv),
    "e_diseases": (med_abstracts, ohsumed),
    "e_aspects": (lambda: absa("laptops"), lambda: absa("restaurants")),
    "e_stock_sentiment": (stock_news, stock_tweets),
    "e_emotion": (emotion_tweets, go_emotions),
    "e_subjectivity": (subj_movies, subj_news),
    "e_web_spam": (youtube_spam, web_spam),
    "e_nli": (snli, sick),
    "e_paraphrase": (lambda: glue_pairs("qqp", "question1", "question2", "quora", "questions on Quora"),
                     lambda: glue_pairs("mrpc", "sentence1", "sentence2", "news_pairs", "sentences of news (MRPC)")),
    "e_fact_check": (fever, climate_fever),
}
RESERVES = {"e_entailment": (scitail, qnli), "e_paraphrase_2": (paws, medical_questions)}


# ------------------------------------------------------------------ writing

def build_one(pair, fa, fb, out):
    done = os.path.join(out, f"{pair}.done")
    if os.path.isfile(done):
        print(f"{pair}: already built", flush=True)
        return True
    try:
        a, b = keep_common(fa(), fb())
        names = []
        for src, tgt in ((a, b), (b, a)):
            m = S.write_shift(pair, "E", src, tgt, out)
            names.append(m["name"])
            print(f"{m['name']}: train={m['n_train']} dev={m['n_dev']} test(target)={m['n_test']} "
                  f"test_in={m['n_test_in']} labels={m['label_names']}", flush=True)
        with open(done, "w", encoding="utf-8") as f:
            f.write("\n".join(names) + "\n")
        return True
    except Exception as exc:  # report and go on with the other pairs
        print(f"ERROR {pair}: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--only", default=None, help="comma-separated pair ids")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if a.only:
        both = {**PAIRS, **RESERVES}
        return 0 if all([build_one(p, *both[p], a.out) for p in a.only.split(",")]) else 1
    ok = [p for p, f in PAIRS.items() if build_one(p, *f, a.out)]
    for p, f in RESERVES.items():
        if len(ok) >= N_PAIRS:
            break
        if build_one(p, *f, a.out):
            ok.append(p)
    failed = [p for p in PAIRS if p not in ok]
    print(f"Pairs built: {len(ok)} of {N_PAIRS}. Failed: {failed or 'none'}", flush=True)
    with open(os.path.join(a.out, "pairs.json"), "w", encoding="utf-8") as f:
        json.dump({"built": ok, "failed": failed}, f, indent=2)
    return 0 if len(ok) >= N_PAIRS else 2


if __name__ == "__main__":
    sys.exit(main())
