"""Modul bersama Proyek UAS PBA - Kelompok HHH.

Dipakai oleh notebook multilabel, notebook NER, dan aplikasi Streamlit supaya
preprocessing / tokenisasi / fitur SAMA PERSIS saat training dan inference.
"""
import json
import re

import numpy as np

LABELS = ["PENGIRIMAN", "LAYANAN_PELANGGAN", "APLIKASI_PERFORMA",
          "USABILITY", "PEMBAYARAN", "PROMO_HARGA"]

LABEL_INFO = {
    "PENGIRIMAN": "Kecepatan, kondisi paket, kurir, ongkir/pengiriman.",
    "LAYANAN_PELANGGAN": "Respons CS, penanganan keluhan, refund/retur, seller.",
    "APLIKASI_PERFORMA": "Aplikasi lambat, error, crash, lag, loading, update/bug.",
    "USABILITY": "Kemudahan/kenyamanan penggunaan, fitur, tampilan, pencarian.",
    "PEMBAYARAN": "Metode bayar, top up, kegagalan transaksi, cicilan/paylater.",
    "PROMO_HARGA": "Diskon, voucher, cashback, harga, gratis ongkir.",
}

# ------------------------------------------------------------------ preprocessing
_URL = re.compile(r"https?://\S+|www\.\S+")
_REPEAT = re.compile(r"(.)\1{2,}")
_WS = re.compile(r"\s+")


def preprocess_text(text: str) -> str:
    """Preprocessing teks UNTUK KLASIFIKASI (bukan untuk NER, agar offset terjaga).

    - huruf kecil, URL dihapus
    - karakter berulang >2 kali dipadatkan menjadi 2 ('bagusss' -> 'baguss')
    - spasi dinormalkan. Emoji dan tanda baca dipertahankan (informatif).
    """
    t = text.lower()
    t = _URL.sub(" ", t)
    t = _REPEAT.sub(r"\1\1", t)
    return _WS.sub(" ", t).strip()


# ------------------------------------------------------------------ label powerset
class LabelPowerset:
    """Label Powerset: tiap kombinasi label = satu kelas untuk classifier multikelas.

    Class ini ada di modul agar model hasil joblib bisa dimuat ulang.
    """

    def __init__(self, base):
        self.base = base

    def fit(self, X, Y):
        keys = [tuple(int(v) for v in r) for r in Y]
        self.classes_ = sorted(set(keys))
        idx = {c: i for i, c in enumerate(self.classes_)}
        self.base.fit(X, [idx[k] for k in keys])
        self.n_labels_ = len(keys[0])
        return self

    def predict(self, X):
        return np.array([self.classes_[i] for i in self.base.predict(X)])

    def decision_function(self, X):
        """Skor per label = jumlah skor kelas kombinasi yang memuat label tsb (softmax)."""
        if hasattr(self.base, "predict_proba"):
            P = self.base.predict_proba(X)
        else:
            D = self.base.decision_function(X)
            D = D - D.max(axis=1, keepdims=True)
            P = np.exp(D)
            P /= P.sum(axis=1, keepdims=True)
        M = np.array(self.classes_)[None, :, :]          # (1, C, L)
        return (P[:, :, None] * M).sum(axis=1)           # marginal per label (0..1)

    predict_proba_labels = decision_function


# ------------------------------------------------------------------ scoring helper
def label_scores(model, X):
    """Skor kontinu per label (n, L) dari model multilabel apa pun di notebook."""
    if isinstance(model, LabelPowerset):
        return model.decision_function(X), "marginal_prob"
    if hasattr(model, "predict_proba"):
        P = model.predict_proba(X)
        if isinstance(P, list):
            P = np.column_stack([p[:, 1] for p in P])
        return np.asarray(P), "prob"
    return np.asarray(model.decision_function(X)), "margin"


def apply_threshold(scores, thr, at_least_one=True):
    pred = (scores >= thr).astype(int)
    if at_least_one:
        empty = pred.sum(axis=1) == 0
        if empty.any():
            pred[np.where(empty)[0], scores[empty].argmax(axis=1)] = 1
    return pred


# ------------------------------------------------------------------ NER: tokenisasi
TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def tokenize(text):
    """Unit token: deretan karakter kata (\\w+) atau satu karakter simbol/emoji.
    Mengembalikan list (token, char_start, char_end) -> offset selalu terjaga."""
    return [(m.group(), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def spans_to_bio(text, entities):
    """Span karakter -> tag BIO per token. Span tidak boleh overlap."""
    toks = tokenize(text)
    tags = ["O"] * len(toks)
    for e in sorted(entities, key=lambda x: x["start"]):
        idx = [i for i, (_, s, en) in enumerate(toks) if s >= e["start"] and en <= e["end"]]
        for k, i in enumerate(idx):
            tags[i] = ("B-" if k == 0 else "I-") + e["label"]
    return toks, tags


def bio_to_spans(text, toks, tags):
    """Tag BIO -> span karakter [{start,end,label,text}]. I- tanpa B- diperlakukan sebagai awal."""
    spans, cur = [], None
    for (w, s, en), tg in zip(toks, tags):
        if tg == "O":
            if cur:
                spans.append(cur)
                cur = None
            continue
        pre, lab = tg.split("-", 1)
        if pre == "B" or cur is None or cur["label"] != lab:
            if cur:
                spans.append(cur)
            cur = {"start": s, "end": en, "label": lab}
        else:
            cur["end"] = en
    if cur:
        spans.append(cur)
    for sp in spans:
        sp["text"] = text[sp["start"]:sp["end"]]
    return spans


# ------------------------------------------------------------------ NER: fitur CRF
def _shape(w):
    s = re.sub("[A-Z]", "A", w)
    s = re.sub("[a-z]", "a", s)
    s = re.sub("[0-9]", "0", s)
    return re.sub(r"(.)\1+", r"\1", s)


def feats_min(toks, i):
    """Baseline: hanya kata (huruf kecil)."""
    return {"w": toks[i][0].lower()}


def feats_rich(toks, i):
    """Fitur kaya: kata, afiks, bentuk, jendela +-2, bigram, posisi."""
    w = toks[i][0]
    lw = w.lower()
    f = {"bias": 1.0, "w": lw, "p2": lw[:2], "p3": lw[:3], "s2": lw[-2:], "s3": lw[-3:],
         "shape": _shape(w), "len": min(len(w), 10), "isdig": w.isdigit(),
         "punct": (not w[0].isalnum()) and w[0] != "_", "title": w.istitle(), "upper": w.isupper()}
    for d in (-2, -1, 1, 2):
        j = i + d
        if 0 <= j < len(toks):
            x = toks[j][0].lower()
            f[f"{d}:w"] = x
            f[f"{d}:s3"] = x[-3:]
        else:
            f[f"{d}:pad"] = 1.0
    if i > 0:
        f["bg-"] = toks[i - 1][0].lower() + "|" + lw
    if i < len(toks) - 1:
        f["bg+"] = lw + "|" + toks[i + 1][0].lower()
    f["BOS"] = i == 0
    f["EOS"] = i == len(toks) - 1
    return f


def sent_features(toks, feat_fn, doc_labels=None, lex_tags=None):
    """Fitur per token. doc_labels: dict label->0/1 (stacking model multilabel);
    lex_tags: tag BIO dari DictTagger (fitur kamus, cross-fitted saat training)."""
    out = []
    for i in range(len(toks)):
        f = feat_fn(toks, i)
        if doc_labels is not None:
            for k, v in doc_labels.items():
                f["doc:" + k] = bool(v)
        if lex_tags is not None:
            f["lex"] = lex_tags[i]
            f["lex-1"] = lex_tags[i - 1] if i > 0 else "BOS"
            f["lex+1"] = lex_tags[i + 1] if i < len(lex_tags) - 1 else "EOS"
        out.append(f)
    return out


class DictTagger:
    """Kamus span dari data train: urutan token (huruf kecil) -> label terbanyak.
    Dipakai sebagai baseline mandiri (predict) dan sebagai sumber fitur CRF (tags)."""

    def fit(self, rows):
        import collections
        cnt = collections.defaultdict(collections.Counter)
        for r in rows:
            toks = tokenize(r["text"])
            for e in r["entities"]:
                key = tuple(w.lower() for (w, s, en) in toks if s >= e["start"] and en <= e["end"])
                if key:
                    cnt[key][e["label"]] += 1
        self.d = {k: c.most_common(1)[0][0] for k, c in cnt.items()}
        self.maxlen = max(len(k) for k in self.d)
        return self

    def _match(self, text):
        toks = tokenize(text)
        low = [t[0].lower() for t in toks]
        i, hits = 0, []
        while i < len(toks):
            for L in range(min(self.maxlen, len(toks) - i), 0, -1):
                k = tuple(low[i:i + L])
                if k in self.d:
                    hits.append((i, L, self.d[k]))
                    i += L
                    break
            else:
                i += 1
        return toks, hits

    def tags(self, text):
        toks, hits = self._match(text)
        tg = ["O"] * len(toks)
        for i, L, lab in hits:
            for j in range(L):
                tg[i + j] = ("B-" if j == 0 else "I-") + lab
        return tg

    def predict_text(self, text):
        toks, hits = self._match(text)
        return [{"start": toks[i][1], "end": toks[i + L - 1][2], "label": lab,
                 "text": text[toks[i][1]:toks[i + L - 1][2]]} for i, L, lab in hits]

    def predict(self, rows):
        return [self.predict_text(r["text"]) for r in rows]


def predict_spans(crf, text, feat_fn=feats_rich, doc_labels=None, lex_tagger=None):
    toks = tokenize(text)
    if not toks:
        return [], toks, []
    lex = lex_tagger.tags(text) if lex_tagger is not None else None
    tags = crf.predict_single(sent_features(toks, feat_fn, doc_labels, lex))
    return bio_to_spans(text, toks, tags), toks, tags


# ------------------------------------------------------------------ NER: evaluasi entity-level
def span_key(e):
    return (e["start"], e["end"], e["label"])


def categorize_errors(gold, pred):
    """Cocokkan span prediksi vs gold satu teks.
    Kategori: correct, boundary (label sama, overlap, batas beda), label (batas sama, label beda),
    boundary_label (overlap, batas & label beda), spurious (prediksi tanpa overlap gold), missed."""
    res = {"correct": [], "boundary": [], "label": [], "boundary_label": [], "spurious": [], "missed": []}
    used = set()
    for p in pred:
        best = None
        for gi, g in enumerate(gold):
            ov = min(p["end"], g["end"]) - max(p["start"], g["start"])
            if ov > 0:
                score = ov / (max(p["end"], g["end"]) - min(p["start"], g["start"]))
                if best is None or score > best[0]:
                    best = (score, gi)
        if best is None:
            res["spurious"].append(p)
            continue
        g = gold[best[1]]
        used.add(best[1])
        same_b = (p["start"], p["end"]) == (g["start"], g["end"])
        same_l = p["label"] == g["label"]
        if same_b and same_l:
            res["correct"].append((p, g))
        elif same_l:
            res["boundary"].append((p, g))
        elif same_b:
            res["label"].append((p, g))
        else:
            res["boundary_label"].append((p, g))
    res["missed"] = [g for gi, g in enumerate(gold) if gi not in used]
    return res


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def relaxed_prf(gold_all, pred_all):
    """Entity-level 'overlap' : prediksi benar jika label sama dan beririsan dengan span gold."""
    tp = fp = fn = 0
    per = {}
    for gold, pred in zip(gold_all, pred_all):
        mg, mp = set(), set()
        for pi, p in enumerate(pred):
            for gi, g in enumerate(gold):
                if p["label"] == g["label"] and min(p["end"], g["end"]) > max(p["start"], g["start"]):
                    mp.add(pi)
                    mg.add(gi)
        tp += len(mp)
        fp += len(pred) - len(mp)
        fn += len(gold) - len(mg)
    return prf(tp, fp, fn)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


# ------------------------------------------------------------------ inference multilabel
def predict_multilabel(bundle, texts):
    """Pipeline inference yang sama dengan training: preprocess -> vectorizer -> model -> threshold."""
    if isinstance(texts, str):
        texts = [texts]
    X = bundle["vectorizer"].transform([preprocess_text(t) for t in texts])
    scores, kind = label_scores(bundle["model"], X)
    pred = apply_threshold(scores, bundle["threshold"], at_least_one=True)
    return scores, pred, kind


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))
