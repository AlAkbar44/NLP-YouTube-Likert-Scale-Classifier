# 🎥 YouTube Sentiment Analysis with BERT & Linear SVM (Likert Scale 1–5)

This project is an end-to-end Natural Language Processing (NLP) pipeline for collecting, preprocessing, and analyzing YouTube comments at scale. It combines a pretrained Multilingual BERT model for automatic Likert-scale pseudo-labeling (1–5) with a Linear Support Vector Machine (Linear SVM) classifier for sentiment classification and market research visualization.

---

# 🚀 Features

- Scrape YouTube comments from multiple videos
- Clean and preprocess text data automatically
- Generate pseudo-labels using Multilingual BERT (Likert Scale 1–5)
- Train a multi-class Linear SVM classifier
- Evaluate model performance using a Confusion Matrix
- Generate Pie Chart and Bar Chart visualizations
- Export processed datasets for further analysis

---

# 🔍 Project Workflow

```
YouTube Videos
        │
        ▼
Comment Scraping
        │
        ▼
Text Cleaning & Preprocessing
        │
        ▼
Multilingual BERT
(Pseudo Labeling)
        │
        ▼
TF-IDF Vectorization
        │
        ▼
Linear SVM Classification
        │
        ▼
Evaluation & Visualization
```

---

# 🛠 Technologies

- Python
- Transformers (Hugging Face)
- Multilingual BERT
- Scikit-learn
- Linear SVM
- TF-IDF Vectorizer
- Pandas
- Matplotlib
- WordCloud
- youtube-comment-downloader

---

# 📌 Main Components

## 1. YouTube Comment Scraping

The project uses the `youtube-comment-downloader` library to collect comments from multiple YouTube videos and export them into a raw CSV dataset.

```python
def scrape(video_urls, max_comments):
```

---

## 2. Text Preprocessing

Collected comments are cleaned by removing URLs, mentions, numbers, punctuation, and English stopwords before model training.

```python
def clean_text(text):
```

---

## 3. Automatic Pseudo Labeling (Likert 1–5)

Since the dataset is unlabeled, the project uses the pretrained `nlptown/bert-base-multilingual-uncased-sentiment` model to generate automatic Likert-scale sentiment labels.

```python
def pseudo_label(df):
```

---

## 4. TF-IDF Feature Extraction & Linear SVM

Cleaned text is transformed into TF-IDF vectors before training a multi-class Linear SVM classifier.

```python
def train_svm(df):
```

---

# 📊 Results

The project automatically generates:

- Likert sentiment distribution
- Percentage distribution
- Confusion Matrix
- Word Clouds
- Processed CSV datasets
- Statistical summaries

| Sentiment Distribution | Likert Frequency |
| ---------------------- | ---------------- |
| *(Insert Pie Chart)* | *(Insert Bar Chart)* |

### Model Evaluation

*(Insert Confusion Matrix Image Here)*

---

# 📂 Project Structure

```text
.
├── scrab_sentimen.py
├── process.log
├── requirements.txt
├── README.md
└── output/
    ├── 1_raw_comments.csv
    ├── 2_clean_comments.csv
    ├── 3_pseudo_labels.csv
    ├── 4_ringkasan_likert.csv
    ├── 5_mean_likert_score.txt
    ├── confusion_matrix.png
    ├── pie_chart.png
    ├── bar_chart.png
    └── wordcloud_*.png
```

---

# ⚙ Installation

```bash
git clone https://github.com/AlAkbar44/NLP-YouTube-Likert-Scale-Classifier.git

cd NLP-YouTube-Likert-Scale-Classifier

pip install -r requirements.txt
```

---

# ▶ Usage

Edit the target video URLs inside:

```python
VIDEO_URLS = [
    "YOUR_YOUTUBE_VIDEO_URL"
]
```

Run the project:

```bash
python3 scrab_sentimen.py
```

---

# 📈 Output

The pipeline exports:

- Raw comments
- Cleaned comments
- Pseudo-labeled dataset
- Likert summary
- Mean sentiment score
- Confusion Matrix
- Pie Chart
- Bar Chart
- Word Clouds

---

# 👨‍💻 Author

**Al Akbar Himawan**

Junior Data Analyst | SQL | Python | NLP | Data Visualization

- LinkedIn: https://www.linkedin.com/in/alakbarhimawan
- GitHub: https://github.com/AlAkbar44
- Email: himawanalakbar6@gmail.com
