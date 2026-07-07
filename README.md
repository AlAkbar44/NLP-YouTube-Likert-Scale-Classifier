# 🎥 YouTube Sentiment Analysis with BERT & Linear SVM (Skala Likert 1-5)

Proyek ini dirancang untuk mengumpulkan, membersihkan, dan menganalisis sentimen komentar dari video YouTube secara massal. Pendekatan yang digunakan adalah kombinasi Deep Learning (**Multilingual BERT**) untuk pelabelan otomatis berbasis Skala Likert (1–5) dan Machine Learning (**Linear SVM**) untuk klasifikasi serta visualisasi riset pasar.

---

## 🚀 Fitur Utama & Penjelasan Kode

Berikut adalah urutan logika kodingan per fitur utama yang digunakan di dalam proyek ini:

### 🔍 1. Scraping Komentar YouTube
Fitur ini menggunakan library `youtube_comment_downloader` untuk mengambil komentar secara massal berdasarkan daftar URL video yang ditentukan dan menyimpannya ke bentuk data mentah (`1_raw_comments.csv`).

<pre><code>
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
    
    df = pd.DataFrame(rows)
    output_path = os.path.join(OUTPUT_DIR, "1_raw_comments.csv")
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return df
</code></pre>

### 🧹 2. Preprocessing Teks & Stopword Removal
Komentar yang berhasil dikumpulkan dibersihkan dari komponen pengganggu analisis seperti tautan web (URL), sebutan akun (@mentions), angka, serta simbol khas media sosial, diikuti pembuangan *Stopwords* bahasa Inggris.

<pre><code>
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)  # Hapus URL
    text = re.sub(r"@\w+", " ", text)             # Hapus mentions
    text = re.sub(r"[^a-zA-Z\s]", " ", text)       # Hapus angka & simbol
    text = " ".join(w for w in text.split() if w not in ENGLISH_STOP_WORDS)
    return text.strip()
</code></pre>

### 🏷️ 3. Pseudo-Labeling Skala Likert (BERT Multilingual)
Karena data komentar tidak memiliki label, fitur ini memanfaatkan pretrained model `nlptown/bert-base-multilingual-uncased-sentiment` yang dilatih khusus memprediksi rating 1–5 bintang, sehingga outputnya secara alami berbentuk ordinal Skala Likert.

<pre><code>
def pseudo_label(df):
    clf = pipeline(
        "sentiment-analysis",
        model="nlptown/bert-base-multilingual-uncased-sentiment"
    )
    scores = []
    for idx, t in enumerate(df["clean_comment"]):
        if not t.strip():
            scores.append(3)
            continue
        r = clf(t[:512])[0]
        star = int(r["label"][0])
        scores.append(star)
        
    df["likert_score"] = scores
    df["sentiment"] = df["likert_score"].map(LIKERT_LABELS)
    return df
</code></pre>

### 🤖 4. Ekstraksi TF-IDF & Pelatihan Model Klasifikasi SVM
Teks bersih dikonversi menjadi matriks fitur angka menggunakan `TfidfVectorizer` (max 5000 fitur), kemudian disahkan menggunakan algoritma `LinearSVC` (SVM 5-Kelas) dengan pembagian data *split* 80:20 secara terstratifikasi (`stratify=y`).

<pre><code>
def train_svm(df):
    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(df["clean_comment"])
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LinearSVC()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
</code></pre>

---

## 📊 Hasil Analisis & Visualisasi Data

Berikut adalah galeri hasil keluaran visualisasi distribusi opini konsumen dan matriks evaluasi performa model:

| Distribusi Persentase (Pie Chart) | Frekuensi Skala Likert (Bar Chart) |
| --- | --- |
| <img src="https://github.com/user-attachments/assets/e4af952c-c9ba-4cb0-9c66-8ff8539fe5d2" width="400" alt="Pie Chart" /> | <img src="https://github.com/user-attachments/assets/01db761b-d405-4700-87fd-bbb8a3de31d4" width="400" alt="Bar Chart" /> |

### 🎯 Evaluasi Model Klasifikasi
Matriks kebingungan (*Confusion Matrix*) berikut menunjukkan seberapa akurat model Linear SVM dalam memprediksi tiap tingkatan skala ordinal 1-5 secara presisi:

<p align="center">
  <img src="https://github.com/user-attachments/assets/789ff10e-0833-4fb0-b2bf-0035e8860a37" width="550" alt="Confusion Matrix" />
</p>

---

## 📁 Struktur Folder & Output
Setelah program selesai dieksekusi, seluruh aset data dan grafik evaluasi riset akan diorganisir secara otomatis ke dalam direktori berikut:

```text
├── scrab_sentimen.py      # Skrip Python utama pipeline analisis
├── process.log            # Catatan log tracking berjalannya program
└── output/                # Folder hasil output analisis (Lokal - Diabaikan oleh Git)
    ├── 1_raw_comments.csv        # Dataset komentar mentah hasil scraping
    ├── 2_clean_comments.csv      # Dataset hasil pembersihan teks
    ├── 3_pseudo_labels.csv       # Data berlabel Skala Likert (1-5)
    ├── 4_ringkasan_likert.csv    # Tabel matriks statistik persentase responden
    ├── 5_mean_likert_score.txt   # Skor rata-rata Likert keseluruhan riset
    ├── confusion_matrix.png      # Grafik matriks evaluasi prediksi model
    ├── pie_chart.png             # Visualisasi persentase distribusi sentimen
    ├── bar_chart.png             # Grafik batang jumlah frekuensi per skala
    └── wordcloud_*.png           # Aset visualisasi kata kunci per titik skala

## 🛠️ Cara Menggunakan Proyek Ini

### 1. Clone Repositori ke Laptop Kamu
git clone [https://github.com/AlAkbar44/NLP-YouTube-Likert-Scale-Classifier.git](https://github.com/AlAkbar44/NLP-YouTube-Likert-Scale-Classifier.git)
cd NLP-YouTube-Likert-Scale-Classifier

### 2. Instalasi Dependensi / Library
pip install pandas scikit-learn transformers matplotlib wordcloud youtube-comment-downloader torch

### 3. Kustomisasi Target Riset
# Buka file scrab_sentimen.py menggunakan VS Code / text editor kamu, lalu sesuaikan:
VIDEO_URLS = [
    "MASUKKAN_URL_VIDEO_YOUTUBE_DI_SINI"
]

### 4. Eksekusi Program
python3 scrab_sentimen.py

---

## 👨‍💻 Author
* **Al Akbar Himawan** - *Digital Business Student | Data Science & Web Scraping Enthusiast*
* LinkedIn: [https://www.linkedin.com/in/alakbarhimawan](https://www.linkedin.com/in/alakbarhimawan)
* Email: himawanalakbar6@gmail.com
