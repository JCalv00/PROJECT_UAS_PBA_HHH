"""Aplikasi Streamlit UAS - Kelompok HHH
Prediksi Multilabel + NER (span evidence) pada ulasan aplikasi e-commerce (Blibli).

Jalankan dari folder streamlit/ :   streamlit run KelpHHH_NLP_app.py
Model dimuat dari ../models (hasil notebook multilabel dan NER); tidak ada path absolut.
"""
import html
import os
import sys

import numpy as np
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import joblib  # noqa: E402
from kelp_nlp import (LABELS, LABEL_INFO, feats_min, feats_rich, label_scores,  # noqa: E402
                      apply_threshold, predict_multilabel, predict_spans, preprocess_text, sigmoid)

MODEL_DIR = os.path.join(ROOT, "models")
ML_PATH = os.path.join(MODEL_DIR, "KelpHHH_best_multilabel_model.joblib")
NER_PATH = os.path.join(MODEL_DIR, "KelpHHH_best_NER_model.joblib")
MAX_CHARS = 3000

COLORS = {"PENGIRIMAN": "#f4a261", "LAYANAN_PELANGGAN": "#e76f51", "APLIKASI_PERFORMA": "#e9c46a",
          "USABILITY": "#2a9d8f", "PEMBAYARAN": "#8ab4f8", "PROMO_HARGA": "#c58af9"}
EXAMPLES = {
    "(ketik sendiri)": "",
    "Pengiriman + CS": "Pengiriman cepat tapi barang rusak dan CS tidak membalas komplain saya",
    "Aplikasi + pembayaran + promo": "Aplikasi sering force close pas bayar pakai OVO, promonya juga menipu",
    "Usability + harga": "Aplikasinya mudah dipakai, harga murah dan sering ada voucher",
    "Ambigu / sulit": "Gratis ongkirnya itu menggoda banget....",
    "Satu aspek": "Gak bisa dibuka setelah update, lemot banget",
}

st.set_page_config(page_title="HHH - Prediksi Aspek Ulasan", page_icon=None, layout="wide")


@st.cache_resource(show_spinner="Memuat model...")
def load_models():
    missing = [p for p in (ML_PATH, NER_PATH) if not os.path.exists(p)]
    if missing:
        return None, None, missing
    return joblib.load(ML_PATH), joblib.load(NER_PATH), []


ml, ner, missing = load_models()
if missing:
    st.error("File model tidak ditemukan. Jalankan notebook `KelpHHH_multilabel_modeling.ipynb` dan "
             "`KelpHHH_NER_modeling.ipynb` terlebih dahulu.\n\n" + "\n".join(f"- `{m}`" for m in missing))
    st.stop()

NER_FEAT = feats_rich if ner["feature_set"] == "rich" else feats_min


def run_ner(text):
    lex = ner["lexicon"] if ner.get("use_lexicon") else None
    spans, toks, tags = predict_spans(ner["crf"], text, NER_FEAT, None, lex)
    return spans, toks, tags


def run_ml(text, thr):
    X = ml["vectorizer"].transform([preprocess_text(text)])
    scores, kind = label_scores(ml["model"], X)
    pred = apply_threshold(scores, thr, at_least_one=True)
    return scores[0], pred[0], kind


def highlight(text, spans):
    out, pos = [], 0
    for s in sorted(spans, key=lambda x: x["start"]):
        out.append(html.escape(text[pos:s["start"]]))
        c = COLORS[s["label"]]
        out.append(f'<mark style="background:{c};padding:1px 4px;border-radius:4px;color:#111">'
                   f'{html.escape(text[s["start"]:s["end"]])}'
                   f'<sub style="font-size:0.62em;margin-left:3px;color:#333">{s["label"]}</sub></mark>')
        pos = s["end"]
    out.append(html.escape(text[pos:]))
    return '<div style="white-space:pre-wrap;line-height:2.1;font-size:1.05rem">' + "".join(out) + "</div>"


def legend():
    chips = " ".join(f'<span style="background:{COLORS[l]};padding:2px 8px;border-radius:10px;color:#111;font-size:0.8rem">{l}</span>' for l in LABELS)
    st.markdown(chips, unsafe_allow_html=True)


def text_input(key):
    ex = st.selectbox("Contoh teks", list(EXAMPLES), key=f"ex_{key}")
    default = EXAMPLES[ex]
    text = st.text_area("Teks ulasan", value=default, height=130, key=f"txt_{key}_{ex}",
                        placeholder="Tulis atau tempel ulasan aplikasi e-commerce (Bahasa Indonesia)...")
    text = (text or "").strip()
    if len(text) > MAX_CHARS:
        st.warning(f"Teks dipotong menjadi {MAX_CHARS} karakter pertama.")
        text = text[:MAX_CHARS]
    return text


def ml_table(scores, pred, thr, kind):
    df = pd.DataFrame({"label": LABELS, "skor": np.round(scores, 3), "prediksi": ["YA" if p else "-" for p in pred]})
    if kind == "margin":
        df["kepercayaan relatif"] = np.round(sigmoid((scores - thr) * 4), 2)
    else:
        df["kepercayaan relatif"] = np.round(scores, 2)
    return df


def interpret_ml(pred, scores):
    labs = [LABELS[i] for i in range(6) if pred[i]]
    top = LABELS[int(np.argmax(scores))]
    s = f"Model memprediksi **{len(labs)} aspek**: " + ", ".join(f"`{l}`" for l in labs) + ". "
    s += f"Aspek dengan skor tertinggi adalah `{top}`. "
    s += " ".join(f"**{l}**: {LABEL_INFO[l]}" for l in labs[:3])
    return s


# ---------------------------------------------------------------- sidebar
st.sidebar.title("HHH - Aspek Ulasan Blibli")
page = st.sidebar.radio("Menu", ["Tentang Model", "Prediksi Multilabel", "Prediksi NER", "Integrated Analysis"])
st.sidebar.caption("Dataset: Indonesian Google Play Review (e-commerce). Taxonomy: 6 aspek.")
st.sidebar.caption("Kelompok HHH - PBA UAS 2026/2027")

# ---------------------------------------------------------------- pages
if page == "Tentang Model":
    st.title("Prediksi Aspek dan Evidence pada Ulasan E-commerce")
    st.write("Aplikasi ini memuat dua model yang dilatih pada gold dataset hasil anotasi dan adjudication UTS "
             "(990 ulasan, 6 aspek). Model **bukan** aturan statis: keduanya dilatih dan disimpan dari notebook modeling.")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Model Multilabel")
        cfg = ml["config"]
        st.write(f"Representasi **TF-IDF {cfg['representasi']}**, algoritma **{cfg['algoritma']}**, strategi **{cfg['strategi']}** (C={cfg['C']}), "
                 f"threshold keputusan {ml['threshold']:.2f} pada skor `{ml['score_type']}`.")
        tm = ml["test_metrics"]
        st.dataframe(pd.DataFrame({"metrik (test)": ["micro-F1", "macro-F1", "weighted-F1", "Hamming loss", "subset accuracy"],
                                   "nilai": [round(tm["micro_f1"], 3), round(tm["macro_f1"], 3), round(tm["weighted_f1"], 3),
                                             round(tm["hamming_loss"], 3), round(tm["subset_acc"], 3)]}), hide_index=True)
    with c2:
        st.subheader("Model NER")
        st.write(f"**{ner['name']}** (CRF, fitur kata/afiks/konteks" + (" + fitur kamus span train" if ner.get("use_lexicon") else "") +
                 f"), c1={ner['c1']}, c2={ner['c2']}, iterasi={ner['max_iterations']}. Skema tag BIO, 13 tag.")
        tn = ner["test_metrics"]
        st.dataframe(pd.DataFrame({"metrik entity-level strict (test)": ["precision", "recall", "F1"],
                                   "nilai": [round(tn["P"], 3), round(tn["R"], 3), round(tn["F1"], 3)]}), hide_index=True)
        st.caption("F1 per tipe (test): " + ", ".join(f"{k} {v:.2f}" for k, v in ner["per_type_test_f1"].items()))
    st.subheader("Taxonomy label")
    st.table(pd.DataFrame({"Label": LABELS, "Cakupan": [LABEL_INFO[l] for l in LABELS]}))
    st.info("Catatan: skor NER strict mengharuskan batas span sama persis dengan gold, sehingga lebih rendah daripada "
            "skor klasifikasi dokumen. Span adalah *evidence* aspek, bukan entitas bernama klasik.")

elif page == "Prediksi Multilabel":
    st.title("Prediksi Multilabel")
    text = text_input("ml")
    thr = st.slider("Threshold keputusan", float(-1.0 if ml["score_type"] == "margin" else 0.05),
                    float(1.0 if ml["score_type"] == "margin" else 0.95), float(ml["threshold"]), 0.05,
                    help="Label diprediksi bila skor >= threshold. Default = nilai terbaik pada validation set. "
                         "Jika tidak ada label yang lolos, label dengan skor tertinggi tetap diberikan.")
    if st.button("Prediksi", type="primary", key="btn_ml"):
        if not text:
            st.warning("Masukkan teks ulasan terlebih dahulu.")
        else:
            scores, pred, kind = run_ml(text, thr)
            st.subheader("Label terprediksi")
            st.markdown(" ".join(f'<span style="background:{COLORS[LABELS[i]]};padding:4px 12px;border-radius:12px;color:#111;font-weight:600">{LABELS[i]}</span>'
                                 for i in range(6) if pred[i]), unsafe_allow_html=True)
            df = ml_table(scores, pred, thr, kind)
            c1, c2 = st.columns([1, 1])
            c1.dataframe(df, hide_index=True, width='stretch')
            c2.bar_chart(df.set_index("label")["skor"])
            if kind == "margin":
                st.caption("Model SVM menghasilkan skor margin (bukan probabilitas). 'Kepercayaan relatif' = sigmoid(4 x (skor - threshold)), "
                           "hanya indikator urutan keyakinan dan tidak terkalibrasi.")
            st.markdown("**Interpretasi:** " + interpret_ml(pred, scores))

elif page == "Prediksi NER":
    st.title("Prediksi NER (Span Evidence)")
    text = text_input("ner")
    if st.button("Ekstrak span", type="primary", key="btn_ner"):
        if not text:
            st.warning("Masukkan teks ulasan terlebih dahulu.")
        else:
            spans, toks, tags = run_ner(text)
            legend()
            st.subheader("Teks dengan highlight")
            st.markdown(highlight(text, spans), unsafe_allow_html=True)
            if spans:
                st.subheader("Span terdeteksi")
                st.dataframe(pd.DataFrame([{"span": s["text"], "label": s["label"], "start": s["start"], "end": s["end"],
                                            "jumlah token": len([1 for (_, a, b) in toks if a >= s["start"] and b <= s["end"]])} for s in spans]),
                             hide_index=True, width='stretch')
                cnt = pd.Series([s["label"] for s in spans]).value_counts()
                st.markdown("**Interpretasi:** model menemukan " + f"**{len(spans)} span** dengan tipe " +
                            ", ".join(f"`{k}` ({v})" for k, v in cnt.items()) + ". Setiap span adalah frasa yang menjadi bukti aspek tersebut.")
            else:
                st.info("Tidak ada span yang terdeteksi pada teks ini. Model hanya mengenali frasa yang mirip dengan pola pada data latih.")
            with st.expander("Detail tokenisasi dan tag BIO"):
                st.dataframe(pd.DataFrame({"token": [t[0] for t in toks], "tag": tags}).T)

else:
    st.title("Integrated Analysis")
    st.write("Menjalankan model multilabel dan model NER pada teks yang sama, lalu membandingkan konsistensinya.")
    text = text_input("int")
    if st.button("Analisis", type="primary", key="btn_int"):
        if not text:
            st.warning("Masukkan teks ulasan terlebih dahulu.")
        else:
            scores, pred, kind = run_ml(text, ml["threshold"])
            spans, toks, tags = run_ner(text)
            ml_set = {LABELS[i] for i in range(6) if pred[i]}
            ner_set = {s["label"] for s in spans}
            legend()
            st.subheader("Highlight NER")
            st.markdown(highlight(text, spans), unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            c1.markdown("**Label multilabel:** " + (", ".join(f"`{l}`" for l in sorted(ml_set)) or "-"))
            c2.markdown("**Tipe dari span NER:** " + (", ".join(f"`{l}`" for l in sorted(ner_set)) or "-"))
            if not ner_set:
                verdict, msg = "NER kosong", "Model NER tidak menemukan span; label dokumen tidak memiliki evidence eksplisit."
            elif ml_set == ner_set:
                verdict, msg = "Konsisten", "Kedua model menyimpulkan himpunan aspek yang sama."
            elif not (ml_set & ner_set):
                verdict, msg = "Kontradiktif", "Tidak ada aspek yang sama; periksa teks karena salah satu model keliru atau teks ambigu."
            elif ner_set < ml_set:
                verdict, msg = "Sebagian konsisten (NER subset)", ("Label tambahan dari model multilabel tidak punya span penjelas: " + ", ".join(f"`{l}`" for l in sorted(ml_set - ner_set)) + ".")
            elif ml_set < ner_set:
                verdict, msg = "Sebagian konsisten (NER superset)", ("Span NER menandai aspek yang tidak diprediksi model multilabel: " + ", ".join(f"`{l}`" for l in sorted(ner_set - ml_set)) + ".")
            else:
                verdict, msg = "Sebagian konsisten (campuran)", "Ada aspek yang sama sekaligus aspek yang hanya diprediksi salah satu model."
            st.subheader("Ringkasan konsistensi")
            st.markdown(f"**{verdict}.** {msg}")
            st.dataframe(ml_table(scores, pred, ml["threshold"], kind), hide_index=True, width='stretch')
            if spans:
                st.dataframe(pd.DataFrame([{"span": s["text"], "label": s["label"], "di label multilabel": "ya" if s["label"] in ml_set else "tidak"} for s in spans]),
                             hide_index=True, width='stretch')
