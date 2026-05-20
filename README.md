# IMDB Sentiment Analysis — From Baselines to Transformers

A full NLP pipeline for binary sentiment classification on IMDB movie reviews. The project benchmarks multiple approaches — from rule-based lexicons to fine-tuned transformer models — and compares their performance systematically.

## Overview

| Step | Approach | Script |
|------|----------|--------|
| 1 | Exploratory Data Analysis | `01_exploracao_dados.py` |
| 2 | Data Cleaning | `02_limpeza_dados_train.py` / `02_limpeza_dados_test.py` |
| 3 | Rule-based Baselines (TextBlob, VADER) | `03_baselines.py` |
| 4 | Lexicon-based (NRC Emotion Lexicon) | `04_lexicon_nrc.py` |
| 5 | Classical ML (LR, Naive Bayes, SVM, Random Forest) | `05_ml_models.py` |
| 6 | Transformers (BERT, DistilBERT) | `06_transformers.py` |
| 7 | Generative AI (GPT-4o) | `07_generative_openai.py` |

## Dataset

[IMDB Movie Reviews](https://ai.stanford.edu/~amaas/data/sentiment/) — 50,000 reviews labeled as positive or negative (balanced).

> The dataset files (`imdb_reviews_train.csv`, `imdb_reviews_test.csv`) are not included in this repository due to size. Download them and place them in the project root before running the scripts.

## Results Summary

| Model | Accuracy |
|-------|----------|
| TextBlob (baseline) | ~70% |
| VADER (baseline) | ~69% |
| NRC Lexicon | ~65% |
| Logistic Regression (TF-IDF) | ~89% |
| LinearSVC (TF-IDF) | ~90% |
| DistilBERT (fine-tuned) | ~92% |
| BERT (fine-tuned) | ~93% |

## Tech Stack

- **Python** 3.9+
- **NLP:** NLTK, TextBlob, VADER, NRC Lexicon, HuggingFace Transformers
- **ML:** scikit-learn (TF-IDF, Logistic Regression, Naive Bayes, SVM, Random Forest)
- **Deep Learning:** PyTorch, HuggingFace `transformers`
- **Generative AI:** OpenAI API (GPT-4o)
- **Visualization:** matplotlib, seaborn

## Setup

```bash
# Clone the repository
git clone https://github.com/<your-username>/imdb-sentiment-analysis.git
cd imdb-sentiment-analysis

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

## Usage

Run the scripts in order. Each script saves its outputs (cleaned CSVs, plots) to the project folder.

```bash
python 01_exploracao_dados.py
python 02_limpeza_dados_train.py
python 02_limpeza_dados_test.py
python 03_baselines.py
python 04_lexicon_nrc.py
python 05_ml_models.py
python 06_transformers.py   # requires GPU for reasonable runtime
python 07_generative_openai.py  # requires OPENAI_API_KEY
```

For the OpenAI script, set your API key as an environment variable:

```bash
set OPENAI_API_KEY=your_key_here   # Windows
# export OPENAI_API_KEY=your_key_here  # macOS/Linux
```

## Authors

- Manuel Martins
- Tomás Vicente
