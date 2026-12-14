# Proyek UAS PBA - Kelompok HHH

Multilabel text classification (6 aspek) dan NER/span evidence pada ulasan aplikasi e-commerce (Blibli, Google Play).
Gold dataset berasal dari hasil anotasi dan adjudication UTS (990 teks); taxonomy tidak diubah.

## Struktur
```
project_uas/
|-- dataset/    KelpHHH_dataset_annotation.jsonl (gold UTS, sumber split)
|               KelpHHH_multilabel_{train,val,test}.csv
|               KelpHHH_ner_{train,val,test}.jsonl     (entities = tanpa overlap; entities_original = gold asli)
|               KelpHHH_split_report.json              (statistik split + bukti leakage check)
|-- notebook/   KelpHHH_multilabel_modeling.ipynb, KelpHHH_NER_modeling.ipynb
|-- models/     KelpHHH_best_multilabel_model.joblib, KelpHHH_best_NER_model.joblib, + CSV/JSON hasil eksperimen
|-- scripts/    make_splits.py (split + resolusi overlap), kelp_nlp.py (preprocessing, BIO, fitur, inference; dipakai notebook dan app)
|-- streamlit/  KelpHHH_NLP_app.py
|-- report/     KelpHHH_laporan_UAS.pdf   |-- code_pdf/ KelpHHH_multilabel_modeling_code_export_UAS, KelpHHH_NER_modeling_code_export_UAS, KelpHHH_code_export_UAS.pdf
`-- KelpHHH_anggota.txt, requirements.txt, README.md
```

## Menjalankan ulang (Python 3.10+)
```
pip install -r requirements.txt
cd notebook
jupyter nbconvert --to notebook --execute --inplace KelpHHH_multilabel_modeling.ipynb   # 1) membuat split + model multilabel (+/- 30 detik)
jupyter nbconvert --to notebook --execute --inplace KelpHHH_NER_modeling.ipynb          # 2) model NER (+/- 4 menit; butuh langkah 1)
cd ../streamlit
streamlit run KelpHHH_NLP_app.py
```
Semua path relatif; jalankan notebook dari folder `notebook/` dan aplikasi dari folder `streamlit/`. Seed global 42.
Urutan penting: notebook NER memakai split dan model multilabel dari notebook pertama.
File model hasil training sudah disertakan, jadi aplikasi dapat langsung dijalankan tanpa menjalankan notebook.

## Input dan output
| Komponen | Input | Output |
|---|---|---|
| make_splits.py (dipanggil notebook 1) | dataset/KelpHHH_dataset_annotation.jsonl | dataset/KelpHHH_multilabel_*.csv, KelpHHH_ner_*.jsonl, KelpHHH_split_report.json |
| Notebook multilabel | dataset/KelpHHH_multilabel_*.csv | models/KelpHHH_best_multilabel_model.joblib, models/KelpHHH_multilabel_*.csv/json |
| Notebook NER | dataset/KelpHHH_ner_*.jsonl, model multilabel | models/KelpHHH_best_NER_model.joblib, models/KelpHHH_NER_*.csv/json |
| Streamlit | models/*.joblib | prediksi multilabel, span NER, analisis konsistensi |

Format CSV multilabel: `id,text,labels,<6 kolom biner>`. Format JSONL NER: `{id,text,labels,entities:[{start,end,label,text}],entities_original}` (offset karakter terhadap `text`).

## Hasil ringkas (test, 152 teks)
- Multilabel: char TF-IDF + Linear SVM (Binary Relevance): micro-F1 0,816; macro-F1 0,798.
- NER: CRF fitur kaya + fitur kamus: entity-level strict F1 0,523 (relaxed 0,750).
Detail, keterbatasan, dan error analysis ada pada laporan dan notebook. Model transformer pretrained tidak digunakan karena HuggingFace tidak dapat diakses saat pengerjaan.

## Panduan video demo (5-10 menit)
1. Jalankan `streamlit run KelpHHH_NLP_app.py` dan tunjukkan menu **Tentang Model** (model hasil training, metrik).
2. **Prediksi Multilabel**: pakai contoh "Aplikasi + pembayaran + promo", tunjukkan label, skor, dan threshold (geser slider).
3. **Prediksi NER**: teks yang sama, tunjukkan highlight span dan tabel span.
4. **Integrated Analysis**: tunjukkan ringkasan konsistensi dan jelaskan sebabnya.
5. Sebutkan bahwa model dimuat dari `models/*.joblib` hasil training (bukan aturan statis).
