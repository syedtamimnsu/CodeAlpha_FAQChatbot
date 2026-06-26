# 🤖 AI/ML FAQ Chatbot

> CodeAlpha AI Internship — Task 2  
> **Author:** Syed Tamim

---

## 📌 Project Description

A web-based FAQ chatbot that answers questions about Artificial Intelligence and Machine Learning. It uses classical NLP techniques — NLTK preprocessing and TF-IDF cosine similarity — to find the most relevant answer from a curated dataset of 35 AI/ML FAQ pairs.

---

## ⚙️ How It Works

```
User types a question
        │
        ▼
  Preprocessing (preprocess.py)
  lowercase → remove punctuation
  → tokenize → remove stopwords
  → lemmatize → clean string
        │
        ▼
  TF-IDF Vectorisation
  (fitted on 35 preprocessed FAQ questions)
  query → sparse TF-IDF vector
        │
        ▼
  Cosine Similarity (matcher.py)
  compare query vector vs all FAQ vectors
  → find best match score
        │
        ▼
  Threshold check
  score >= 0.3  →  return matched answer + confidence %
  score <  0.3  →  return fallback message
        │
        ▼
  Gradio Chat UI (app.py)
  display answer in chat bubble
  show colour-coded confidence badge
```

---

## 🛠️ Installation

> **Python 3.9 or later required.**

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/CodeAlpha_FAQChatbot.git
cd CodeAlpha_FAQChatbot
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

NLTK data (stopwords, punkt, wordnet) downloads automatically on first run.

---

## ▶️ How to Run

```bash
python app.py
```

The browser opens automatically at **http://localhost:7860**

---

## 💡 Sample Questions to Try

| Category | Example Question |
|---|---|
| ML Basics | What is machine learning? |
| ML Basics | What is the difference between supervised and unsupervised learning? |
| Deep Learning | What is a neural network? |
| Deep Learning | What is backpropagation? |
| Deep Learning | What is an LSTM? |
| NLP | What is natural language processing? |
| NLP | What is BERT? |
| NLP | What is TF-IDF? |
| Computer Vision | What is a convolutional neural network? |
| Libraries | What is the difference between TensorFlow and PyTorch? |
| Libraries | What is scikit-learn? |
| Career | How do I start a career in AI? |
| Career | What Python libraries should I learn for data science? |

---

## 📁 Project Structure

```
CodeAlpha_FAQChatbot/
├── app.py           # Gradio web UI — main entry point
├── preprocess.py    # NLTK preprocessing + TF-IDF vectorizer
├── matcher.py       # Cosine similarity matching engine
├── faq_data.json    # 35 curated AI/ML FAQ question-answer pairs
├── requirements.txt # Python dependencies
└── README.md        # This file
```

---

## 🎨 UI Features

- Chat bubble layout (user messages on the right, bot on the left)
- Colour-coded confidence badge under each answer:
  - 🟢 ≥70% — high confidence
  - 🟡 40–70% — medium confidence
  - 🟠 <40% — low confidence (still above threshold)
  - ⚪ No match — fallback message shown
- 8 clickable example question buttons
- Clear conversation button
- Press **Enter** or click **Send** to submit

---

## 📦 Libraries Used

| Library | Version | Purpose |
|---|---|---|
| `gradio` | >=4.0.0 | Web chat UI |
| `nltk` | >=3.8.0 | Tokenization, stopwords, lemmatization |
| `scikit-learn` | >=1.3.0 | TF-IDF vectorisation, cosine similarity |
| `numpy` | >=1.24.0 | Array operations |

---

## 📄 License

Created for the CodeAlpha AI Internship Program. Free for educational use.
