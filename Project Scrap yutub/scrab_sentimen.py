import os
import re
import time
import logging
import pickle
import pandas as pd
import matplotlib.pyplot as plt

from youtube_comment_downloader import YoutubeCommentDownloader
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)
from transformers import pipeline
from wordcloud import WordCloud

# 1. Konfigurasi Logging Proses
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("process.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)

VIDEO_URLS = [
    "https://youtube.com/shorts/oYAnEH0JoqI?si=6ahP2uQo3P6J87nK",
    "https://youtu.be/-aHFboq0XNw?si=PPVxjQVH4cWa7meL",
    "https://youtu.be/KEDZ2Id0mg4?si=Wi1IcGLMi8Uf3YiL"
]

MAX_COMMENTS_PER_VIDEO = 1000
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================================================
# Definisi Skala Likert 1-5
# Skala ini yang dipakai konsisten di seluruh pipeline (label, urutan warna,
# urutan tabel, dst) sehingga hasil akhirnya siap dipakai untuk penelitian.
# ==========================================================================
LIKERT_LABELS = {
    1: "Sangat Negatif",
    2: "Negatif",
    3: "Netral",
    4: "Positif",
    5: "Sangat Positif",
}
LIKERT_ORDER = [1, 2, 3, 4, 5]  # urutan tetap dari paling negatif ke paling positif
LIKERT_COLORS = {
    1: "#B71C1C",  # merah tua - Sangat Negatif
    2: "#EF5350",  # merah muda - Negatif
    3: "#9E9E9E",  # abu-abu - Netral
    4: "#66BB6A",  # hijau muda - Positif
    5: "#1B5E20",  # hijau tua - Sangat Positif
}


# 2. Fitur: Scraping komentar YouTube
def scrape(video_urls, max_comments):
    downloader = YoutubeCommentDownloader()
    rows = []
    for url in video_urls:
        logging.info(f"Memulai scraping untuk URL: {url}")
        try:
            comments = downloader.get_comments_from_url(url, sort_by=1)
            count = 0
            for c in comments:
                rows.append({
                    "video_url": url,
                    "author": c.get("author"),
                    "comment": c.get("text"),
                    "likes": c.get("votes"),
                    "time": c.get("time")
                })
                count += 1
                if count >= max_comments:
                    break
            logging.info(f"Berhasil mengumpulkan {count} komentar dari {url}")
        except Exception as e:
            logging.error(f"Gagal melakukan scraping pada {url}: {e}")
        time.sleep(1)

    if not rows:
        logging.warning("Tidak ada komentar yang berhasil di-scrape. Menggunakan data kosong.")

    df = pd.DataFrame(rows)
    output_path = os.path.join(OUTPUT_DIR, "1_raw_comments.csv")
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    logging.info(f"Data mentah disimpan ke {output_path}")
    return df


# 3. Fitur: Text preprocessing & Stopword removal
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)  # Hapus URL
    text = re.sub(r"@\w+", " ", text)             # Hapus mentions
    text = re.sub(r"[^a-zA-Z\s]", " ", text)       # Hapus angka & simbol
    text = " ".join(w for w in text.split() if w not in ENGLISH_STOP_WORDS)
    return text.strip()


def preprocess(df):
    logging.info("Memulai tahap preprocessing teks...")
    if df.empty or "comment" not in df.columns:
        logging.error("DataFrame kosong atau tidak memiliki kolom 'comment'!")
        return df

    df = df.dropna(subset=["comment"]).copy()
    df["clean_comment"] = df["comment"].apply(clean_text)
    df = df[df["clean_comment"].str.len() > 2]

    output_path = os.path.join(OUTPUT_DIR, "2_clean_comments.csv")
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    logging.info(f"Preprocessing selesai. Data bersih disimpan ke {output_path}")
    return df


# ==========================================================================
# 4. Fitur: Pseudo-labeling dengan skala Likert 1-5
#    Model 'nlptown/bert-base-multilingual-uncased-sentiment' dilatih khusus
#    untuk memprediksi rating 1-5 bintang dari sebuah teks (mis. review
#    produk), sehingga outputnya secara alami sudah berbentuk skala Likert
#    dan tidak perlu dipetakan lagi dari 2 kelas menjadi 5 kelas.
# ==========================================================================
def pseudo_label(df):
    logging.info("Memulai proses pseudo-labeling skala Likert (1-5) dengan BERT multilingual...")
    if df.empty:
        logging.warning("Data kosong, melewati proses pseudo-labeling.")
        df["likert_score"] = []
        df["sentiment"] = []
        return df

    clf = pipeline(
        "sentiment-analysis",
        model="nlptown/bert-base-multilingual-uncased-sentiment"
    )

    scores = []
    for idx, t in enumerate(df["clean_comment"]):
        if not t.strip():
            scores.append(3)  # anggap netral kalau teks kosong setelah cleaning
            continue
        r = clf(t[:512])[0]
        # Label model ini berformat "1 star" s.d. "5 stars"
        star = int(r["label"][0])
        scores.append(star)
        if (idx + 1) % 100 == 0:
            logging.info(f"Telah melabeli {idx + 1} komentar...")

    df["likert_score"] = scores
    df["sentiment"] = df["likert_score"].map(LIKERT_LABELS)

    output_path = os.path.join(OUTPUT_DIR, "3_pseudo_labels.csv")
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    logging.info(f"Pseudo-labeling selesai. Hasil disimpan ke {output_path}")
    return df


# ==========================================================================
# 5. Fitur: Modeling (TF-IDF & SVM) 5-kelas, Evaluasi, Visualisasi, Save Model
# ==========================================================================
def train_svm(df):
    if df.empty or "sentiment" not in df.columns:
        logging.error("Data tidak valid untuk training model.")
        return

    logging.info("Memulai ekstraksi fitur dengan TF-IDF Vectorizer...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(df["clean_comment"])
    y = df["sentiment"]

    if len(y.unique()) < 2:
        logging.error("Training dibatalkan karena data hanya memiliki 1 jenis kelas sentimen.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    logging.info("Melatih model Linear SVM (5 kelas skala Likert)...")
    model = LinearSVC()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)
    p, r, f, _ = precision_recall_fscore_support(y_test, pred, average="weighted")

    logging.info("=== EVALUASI MODEL ===")
    logging.info(f"Accuracy : {acc:.4f}")
    logging.info(f"Precision: {p:.4f}")
    logging.info(f"Recall   : {r:.4f}")
    logging.info(f"F1-Score : {f:.4f}")

    report = classification_report(y_test, pred)
    logging.info(f"\nClassification Report:\n{report}")

    # Urutan label tetap dari Sangat Negatif -> Sangat Positif, biar
    # confusion matrix dan grafik gampang dibaca urut skalanya
    ordered_labels = [LIKERT_LABELS[i] for i in LIKERT_ORDER if LIKERT_LABELS[i] in model.classes_]
    ordered_colors = [LIKERT_COLORS[i] for i in LIKERT_ORDER if LIKERT_LABELS[i] in model.classes_]

    logging.info("Membuat grafik Confusion Matrix...")
    cm = confusion_matrix(y_test, pred, labels=ordered_labels)
    disp = ConfusionMatrixDisplay(cm, display_labels=ordered_labels)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp.plot(cmap="Blues", ax=ax, xticks_rotation=30)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()

    # Pie chart distribusi skala Likert, urut & berwarna gradasi merah->hijau
    logging.info("Membuat grafik Pie Chart distribusi skala Likert...")
    counts = df["sentiment"].value_counts().reindex(ordered_labels).fillna(0)
    plt.figure(figsize=(7, 7))
    plt.pie(counts.values, labels=counts.index, autopct="%1.1f%%",
            colors=ordered_colors, startangle=90)
    plt.title("Distribusi Sentimen (Skala Likert 1-5)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "pie_chart.png"), dpi=150)
    plt.close()

    # Bar chart jumlah komentar per titik skala Likert
    logging.info("Membuat grafik Bar Chart distribusi skala Likert...")
    plt.figure(figsize=(8, 5))
    plt.bar(counts.index, counts.values, color=ordered_colors)
    plt.title("Jumlah Komentar per Skala Likert")
    plt.xlabel("Kategori Sentimen (Skala Likert)")
    plt.ylabel("Jumlah Komentar")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "bar_chart.png"), dpi=150)
    plt.close()

    # Tabel ringkasan skala Likert (mean score, dst) -> berguna untuk laporan penelitian
    logging.info("Membuat tabel ringkasan skala Likert...")
    summary = df.groupby("likert_score").agg(
        jumlah=("likert_score", "count")
    ).reindex(LIKERT_ORDER).fillna(0)
    summary["label"] = [LIKERT_LABELS[i] for i in LIKERT_ORDER]
    summary["persentase"] = (summary["jumlah"] / summary["jumlah"].sum() * 100).round(2)
    summary = summary[["label", "jumlah", "persentase"]]
    summary.to_csv(os.path.join(OUTPUT_DIR, "4_ringkasan_likert.csv"))

    mean_score = df["likert_score"].mean()
    logging.info(f"Rata-rata skor Likert keseluruhan: {mean_score:.2f} dari skala 1-5")
    with open(os.path.join(OUTPUT_DIR, "5_mean_likert_score.txt"), "w") as fmean:
        fmean.write(f"Rata-rata skor Likert: {mean_score:.2f} dari skala 1-5\n")
        fmean.write(f"Jumlah total komentar dianalisis: {len(df)}\n")

    # WordCloud per titik skala Likert
    logging.info("Membuat visualisasi WordCloud per kategori Likert...")
    for i in LIKERT_ORDER:
        label = LIKERT_LABELS[i]
        text_subset = " ".join(df[df["sentiment"] == label]["clean_comment"])
        if text_subset.strip():
            wc = WordCloud(width=800, height=400, background_color="white", max_words=100).generate(text_subset)
            plt.figure(figsize=(10, 5))
            plt.imshow(wc, interpolation="bilinear")
            plt.axis("off")
            plt.title(f"WordCloud - {label} ({i})")
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, f"wordcloud_{i}_{label.replace(' ', '_').lower()}.png"), dpi=150)
            plt.close()
        else:
            logging.warning(f"Teks untuk kategori '{label}' kosong, WordCloud dilewati.")

    # Simpan model & vectorizer
    model_path = os.path.join(OUTPUT_DIR, "svm_model.pkl")
    vec_path = os.path.join(OUTPUT_DIR, "tfidf_vectorizer.pkl")

    with open(model_path, "wb") as f_model:
        pickle.dump(model, f_model)
    with open(vec_path, "wb") as f_vec:
        pickle.dump(vectorizer, f_vec)

    logging.info(f"Model berhasil disimpan di: {model_path}")
    logging.info(f"Vectorizer berhasil disimpan di: {vec_path}")


if __name__ == "__main__":
    logging.info("=== PROGRAM ANALISIS SENTIMEN SKALA LIKERT DIMULAI ===")
    raw = scrape(VIDEO_URLS, MAX_COMMENTS_PER_VIDEO)
    clean = preprocess(raw)
    labeled = pseudo_label(clean)
    train_svm(labeled)
    logging.info("=== PROGRAM SELESAI DENGAN SUKSES ===")