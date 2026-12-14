"""Membuat split train/val/test (70/15/15) dari gold dataset UTS.

Dijalankan dari notebook multilabel (atau manual: python scripts/make_splits.py).
Deterministik (SEED=42). Output ke dataset/:
  KelpHHH_multilabel_{train,val,test}.csv
  KelpHHH_ner_{train,val,test}.jsonl
  KelpHHH_split_report.json   (statistik + bukti pemeriksaan leakage)

Aturan resolusi span tumpang tindih (BIO satu lapis tidak bisa menyimpan span
yang overlap): span diurutkan berdasarkan (panjang karakter terbesar, label
paling jarang di data TRAIN, posisi awal); span yang bertabrakan dengan span
yang sudah dipilih dibuang. Span asli tetap disimpan di field `entities_original`.
"""
import json
import os
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

SEED = 42
LABELS = ["PENGIRIMAN", "LAYANAN_PELANGGAN", "APLIKASI_PERFORMA",
          "USABILITY", "PEMBAYARAN", "PROMO_HARGA"]
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DS = os.path.join(ROOT, "dataset")
GOLD = os.path.join(DS, "KelpHHH_dataset_annotation.jsonl")


def norm(t):
    return re.sub(r"\W+", "", t.lower())


def resolve_overlap(entities, rarity):
    """Kembalikan (span_tanpa_overlap, jumlah_dibuang)."""
    order = sorted(entities, key=lambda e: (-(e["end"] - e["start"]),
                                            rarity.get(e["label"], 0), e["start"]))
    kept = []
    for e in order:
        if all(e["end"] <= k["start"] or e["start"] >= k["end"] for k in kept):
            kept.append(e)
    kept.sort(key=lambda e: e["start"])
    return kept, len(entities) - len(kept)


def main():
    rows = [json.loads(l) for l in open(GOLD, encoding="utf-8")]
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == len(ids), "id tidak unik"
    Y = np.array([[int(l in r["labels"]) for l in LABELS] for r in rows])
    X = np.arange(len(rows))

    # 1) test 15%  2) val 15% dari total (= 15/85 dari sisa)
    s1 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    rest, test = next(s1.split(X, Y))
    s2 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=SEED)
    tr_i, va_i = next(s2.split(rest, Y[rest]))
    train, val = rest[tr_i], rest[va_i]
    split = {"train": train, "val": val, "test": test}

    # frekuensi label span di train -> tie-break (label lebih jarang diprioritaskan)
    span_freq = Counter(e["label"] for i in train for e in rows[i]["entities"])
    rarity = {l: span_freq[l] for l in LABELS}

    report = {"seed": SEED, "n_total": len(rows), "splits": {}}
    for name, idx in split.items():
        idx = sorted(idx.tolist())
        sub = [rows[i] for i in idx]
        # multilabel CSV
        df = pd.DataFrame({"id": [r["id"] for r in sub], "text": [r["text"] for r in sub],
                           "labels": ["|".join(r["labels"]) for r in sub]})
        for l in LABELS:
            df[l] = [int(l in r["labels"]) for r in sub]
        df.to_csv(os.path.join(DS, f"KelpHHH_multilabel_{name}.csv"), index=False, encoding="utf-8")
        # NER JSONL
        dropped = 0
        with open(os.path.join(DS, f"KelpHHH_ner_{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in sub:
                kept, d = resolve_overlap(r["entities"], rarity)
                dropped += d
                f.write(json.dumps({"id": r["id"], "text": r["text"], "labels": r["labels"],
                                    "entities": kept, "entities_original": r["entities"]},
                                   ensure_ascii=False) + "\n")
        report["splits"][name] = {
            "n": len(sub),
            "label_counts": {l: int(df[l].sum()) for l in LABELS},
            "n_spans_original": sum(len(r["entities"]) for r in sub),
            "n_spans_dropped_overlap": dropped,
        }

    # pemeriksaan leakage
    sets = {n: set(rows[i]["id"] for i in idx) for n, idx in split.items()}
    nsets = {n: set(norm(rows[i]["text"]) for i in idx) for n, idx in split.items()}
    chk = {}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        chk[f"{a}_{b}"] = {"id_overlap": len(sets[a] & sets[b]),
                           "text_overlap_normalized": len(nsets[a] & nsets[b])}
    report["leakage_check"] = chk
    report["total_union"] = len(sets["train"] | sets["val"] | sets["test"])
    assert all(v == 0 for c in chk.values() for v in c.values()), "LEAKAGE"
    assert report["total_union"] == len(rows)
    json.dump(report, open(os.path.join(DS, "KelpHHH_split_report.json"), "w"), indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    sys.exit(main())
