"""Models: sparse, scratch torch models, byte-level BPE, HF fine-tune, frozen embeddings."""
from __future__ import annotations

import copy
import warnings

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .textproc import SPARSE_PARAMS
from .vocab import N_BUCKETS, type_tables

D_MODEL = 128


# ---------------------------------------------------------------- sparse models

def macro_f1(y_true, y_pred) -> float:
    """Macro-F1 over the classes that occur in y_true (the scored split)."""
    from sklearn.metrics import f1_score
    labels = np.unique(np.asarray(y_true))
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def fit_sparse(kind: str, train_texts, y_train, dev_texts, y_dev) -> dict:
    """S1 and S2: TF-IDF + logistic regression (C on dev). S3: counts + NB (alpha on dev).

    Returns dict with predict(texts), n_params, train_hash (hashed train counts for coverage), best_param.
    """
    from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
    from .coverage import sparse_train_hash
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.exceptions import ConvergenceWarning

    params = dict(SPARSE_PARAMS[kind])
    cv = CountVectorizer(**params)
    xtr = cv.fit_transform(train_texts)
    tt = None if kind == "counts_word" else TfidfTransformer(sublinear_tf=True).fit(xtr)

    def feats(x):
        return tt.transform(x) if tt is not None else x

    xtr_f = feats(xtr)
    xdev_f = feats(cv.transform(dev_texts))
    if kind == "counts_word":
        grid = [(a, MultinomialNB(alpha=a)) for a in (0.1, 1.0)]
    else:
        grid = [(c, LogisticRegression(C=c, max_iter=200)) for c in (0.1, 1.0, 10.0)]
    best = None
    for param, clf in grid:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf.fit(xtr_f, y_train)
        f1 = macro_f1(y_dev, clf.predict(xdev_f))
        if best is None or f1 > best[0]:
            best = (f1, param, clf)
    _, param, clf = best
    if kind == "counts_word":
        n_params = clf.feature_log_prob_.size + clf.class_log_prior_.size
    else:
        n_params = clf.coef_.size + clf.intercept_.size
    return dict(
        predict=lambda texts: clf.predict(feats(cv.transform(texts))),
        n_params=int(n_params),
        train_hash=sparse_train_hash(kind, train_texts, cv.get_feature_names_out()),
        best_param=param,
        best_dev_f1=best[0],
        objects=dict(vectorizer=cv, tfidf=tt, clf=clf),
    )


# ---------------------------------------------------------------- embeddings

def make_embedding(n_rows: int, d: int, std: float, frozen_rows=()) -> nn.Embedding:
    """Embedding N(0, std). Row 0 (PAD) and frozen rows are zero and get no gradient."""
    emb = nn.Embedding(n_rows, d, padding_idx=0)
    with torch.no_grad():
        emb.weight.normal_(0.0, std)
        emb.weight[0] = 0.0
        for r in frozen_rows:
            emb.weight[r] = 0.0
    if frozen_rows:
        rows = torch.tensor(list(frozen_rows), dtype=torch.long)
        emb.weight.register_hook(lambda g, rows=rows: g.index_fill(0, rows.to(g.device), 0.0))
    return emb


class SubwordEmbedding(nn.Module):
    """Word vector = mean of hashed char n-gram vectors + word vector if known (E2).

    Input ids are type ids (see vocab.encode). Call set_types(vocab) before use.
    """

    def __init__(self, n_rows: int, d: int, std: float):
        super().__init__()
        self.word = make_embedding(n_rows, d, std)
        self.bucket = nn.EmbeddingBag(N_BUCKETS, d, mode="mean")
        with torch.no_grad():
            self.bucket.weight.normal_(0.0, std)
        self.flat = self.offsets = self.type_row = None

    def set_types(self, vocab):
        flat, offsets, type_row = type_tables(vocab)
        dev = self.word.weight.device
        self.flat = torch.from_numpy(flat).to(dev)
        self.offsets = torch.from_numpy(offsets).to(dev)
        self.type_row = torch.from_numpy(type_row).to(dev)

    def forward(self, ids):
        uniq, inv = torch.unique(ids, return_inverse=True)
        starts = self.offsets[uniq]
        lens = self.offsets[uniq + 1] - starts
        first = torch.cumsum(lens, 0) - lens
        total = int(lens.sum())
        idx = (torch.arange(total, device=ids.device)
               - torch.repeat_interleave(first, lens) + torch.repeat_interleave(starts, lens))
        vec = self.bucket(self.flat[idx], first) + self.word(self.type_row[uniq])
        return vec[inv]


# ---------------------------------------------------------------- scratch classifiers

class Pool(nn.Module):
    """Mean pooling, dropout 0.2, linear. PAD is masked. ZERO positions count in the mean."""

    def __init__(self, emb, d, n_classes, dropout=0.2):
        super().__init__()
        self.emb = emb
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(d, n_classes)

    def forward(self, ids):
        mask = (ids != 0).unsqueeze(-1).float()
        x = self.emb(ids) * mask
        pooled = x.sum(1) / mask.sum(1).clamp(min=1.0)
        return self.fc(self.drop(pooled))


class KimCNN(nn.Module):
    """Kim (2014): widths 3, 4, 5 with 100 filters each, max over time."""

    def __init__(self, emb, d, n_classes, widths=(3, 4, 5), n_filters=100, dropout=0.5):
        super().__init__()
        self.emb = emb
        self.convs = nn.ModuleList(nn.Conv1d(d, n_filters, w) for w in widths)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(n_filters * len(widths), n_classes)

    def forward(self, ids):
        x = self.emb(ids).transpose(1, 2)
        lens = (ids != 0).sum(1, keepdim=True)
        feats = []
        for c in self.convs:
            h = F.relu(c(x))
            pos = torch.arange(h.shape[2], device=ids.device).unsqueeze(0)
            # Valid windows lie inside the doc. A doc shorter than the width keeps window 0.
            # The result does not depend on how much padding the batch has.
            valid = ((pos + c.kernel_size[0]) <= lens) | (pos == 0)
            feats.append(h.masked_fill(~valid.unsqueeze(1), float("-inf")).max(dim=2).values)
        return self.fc(self.drop(torch.cat(feats, dim=1)))


class TransformerClf(nn.Module):
    """Encoder with learned CLS and learned positions."""

    def __init__(self, emb, d, n_classes, heads, layers=2, d_ff=256, max_len=256,
                 dropout=0.1, init_std=1.0):
        super().__init__()
        self.emb = emb
        self.cls = nn.Parameter(torch.randn(1, 1, d) * init_std)
        self.pos = nn.Parameter(torch.randn(max_len + 1, d) * init_std)
        layer = nn.TransformerEncoderLayer(d, heads, d_ff, dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.fc = nn.Linear(d, n_classes)

    def forward(self, ids):
        b, n = ids.shape
        x = torch.cat([self.cls.expand(b, -1, -1), self.emb(ids)], dim=1) + self.pos[: n + 1]
        pad = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=ids.device), ids == 0], dim=1)
        h = self.enc(x, src_key_padding_mask=pad)
        return self.fc(h[:, 0])


def build_scratch(model: str, n_rows: int, n_classes: int, *, subword: bool = False,
                  frozen_rows=(), heads: int | None = None, layers: int = 2,
                  emb_init_std: float = 1.0, d: int = D_MODEL, max_len: int = 256,
                  seed: int = 0) -> nn.Module:
    """Build pool, cnn or transformer. The embedding is `model.emb`."""
    torch.manual_seed(seed)
    if subword:
        emb = SubwordEmbedding(n_rows, d, emb_init_std)
    else:
        emb = make_embedding(n_rows, d, emb_init_std, frozen_rows)
    if model == "pool":
        return Pool(emb, d, n_classes)
    if model == "cnn":
        return KimCNN(emb, d, n_classes)
    if model == "transformer":
        return TransformerClf(emb, d, n_classes, heads=heads or 4, layers=layers,
                              max_len=max_len, init_std=emb_init_std)
    raise ValueError(f"unknown scratch model: {model}")


def with_extra_rows(model: nn.Module, n_new: int, std: float, seed: int) -> nn.Module:
    """Copy of the model with n_new extra random embedding rows (random_rows, corrupted test)."""
    m = copy.deepcopy(model)
    w = m.emb.weight.data
    g = torch.Generator().manual_seed(seed)
    extra = torch.randn(n_new, w.shape[1], generator=g) * std
    m.emb.weight = nn.Parameter(torch.cat([w.cpu(), extra]).to(w.device))
    return m


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def count_nonembedding(model: nn.Module) -> int:
    """Parameters outside nn.Embedding and nn.EmbeddingBag modules."""
    emb = {id(p) for m in model.modules() if isinstance(m, (nn.Embedding, nn.EmbeddingBag))
           for p in m.parameters()}
    return int(sum(p.numel() for p in model.parameters() if id(p) not in emb))


# ---------------------------------------------------------------- byte-level BPE (B1)

def train_bpe(texts, vocab_size: int):
    """Byte-level BPE trained on the given (train) texts only."""
    from tokenizers import ByteLevelBPETokenizer
    tok = ByteLevelBPETokenizer()
    tok.train_from_iterator(list(texts), vocab_size=vocab_size, min_frequency=2,
                            special_tokens=[], show_progress=False)
    return tok


def bpe_ids(tok, texts, max_len: int = 256) -> list[list[int]]:
    """Token ids shifted by 1 so that 0 stays PAD."""
    return [[i + 1 for i in e.ids[:max_len]] for e in tok.encode_batch(list(texts))]


# ---------------------------------------------------------------- pretrained (P1, P2)

def load_hf_classifier(model_path: str, n_classes: int):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from .pairing import RANDOM_PREFIX
    path = model_path[len(RANDOM_PREFIX):] if model_path.startswith(RANDOM_PREFIX) else model_path
    tok = AutoTokenizer.from_pretrained(path, use_fast=True)
    if model_path.startswith(RANDOM_PREFIX):  # no pretraining: same architecture, random weights
        from transformers import AutoConfig
        model = AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(path, num_labels=n_classes))
    else:
        import torch
        # float32 master weights: some checkpoints (Qwen3) load as bfloat16, which the fp16 GradScaler refuses
        model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=n_classes, torch_dtype=torch.float32)
    if tok.pad_token is None:  # decoder LLMs
        tok.pad_token = tok.eos_token
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tok.pad_token_id
    if getattr(model.config, "is_decoder", False) or "qwen" in path.lower():
        model.gradient_checkpointing_enable()  # fits batch 32 x 256 on 24 GB
    return model, tok


def load_sentence_encoder(model_path: str, device: str = "cpu", dtype: str | None = None):
    """dtype "float16" loads the weights in half precision on CUDA (registry field 'dtype'); else float32."""
    from sentence_transformers import SentenceTransformer
    if dtype == "float16" and str(device).startswith("cuda"):
        import torch
        return SentenceTransformer(model_path, device=device, model_kwargs={"torch_dtype": torch.float16})
    return SentenceTransformer(model_path, device=device)


def embed_texts(encoder, texts, batch_size: int = 64, max_len: int = 256) -> np.ndarray:
    encoder.max_seq_length = max_len
    return encoder.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                          convert_to_numpy=True, show_progress_bar=False)


def fit_frozen_lr(x_train, y_train, x_dev, y_dev):
    """Logistic regression on frozen embeddings. C in {1, 10, 100} chosen on dev.

    Returns (classifier, C, best dev macro-F1)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    best = None
    for c in (1.0, 10.0, 100.0):
        clf = LogisticRegression(C=c, max_iter=300)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf.fit(x_train, y_train)
        f1 = macro_f1(y_dev, clf.predict(x_dev))
        if best is None or f1 > best[0]:
            best = (f1, c, clf)
    return best[2], best[1], best[0]
