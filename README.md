# Movie Genre NLP: Language Modeling & Classification

Text preprocessing, Markov (n-gram) language modeling, and supervised genre classification on the Kaggle [Movie Genre](https://www.kaggle.com/datasets/lykin22/movie-genre) dataset (movie script excerpts labeled by genre).

## What it does

### 1. Text Preprocessing
* Sentence segmentation, tokenization (lowercased), stop words removal, punctuation and number removal, and Porter stemming.

### 2. N-gram Language Model (`movie_genre_nlp.py`)
* **N-grams**: Counts unigrams, bigrams, and trigrams on the training set, with `<s>` / `</s>` markers per document.
* **Markov assumption**: Computes `P(w_i | w_{i-1}) = C(w_{i-1}, w_i) / C(w_{i-1})`, shows the step-by-step calculation on a sample document, and computes the log probability and perplexity of the dataset.
* **Laplace smoothing**: Used on the test set to avoid zero probabilities.

### 3. Genre Classification (`classification.py`)
* **Train / Validation Split**: Stratified 80/20 split on the labeled training set.
* **Feature Extraction**: Compares three text vectorization techniques:
  * **Binary**: Presence/absence (`1`/`0`) via `CountVectorizer(binary=True)`.
  * **Count**: Word frequency (Bag of Words) via `CountVectorizer()`.
  * **TF-IDF**: Term frequency-inverse document frequency via `TfidfVectorizer()`.
* **Classifiers**: Trains and evaluates **Multinomial Naive Bayes** and **Linear SVM (`LinearSVC`)** across all feature extraction methods (6 combinations).
* **Evaluation**: Outputs accuracy for every combination, plus a full classification report and confusion matrix plot for the best-performing model.

## Project structure

```text
NLP_Project/
├── movie_genre_nlp.py
├── classification.py          # Update this filename if named differently
├── kaggle_movie_train.csv
├── kaggle_movie_test.csv
└── README.md
```

## Setup

Requires Python 3.8+.

```bash
python3 -m venv venv
source venv/bin/activate
pip install pandas nltk scikit-learn matplotlib
```

NLTK data (`punkt`, `punkt_tab`, `stopwords`) is downloaded automatically on the first run.

## Run

**1. N-gram Language Model** (takes ~2–5 minutes, ~4 GB RAM):
```bash
python movie_genre_nlp.py
```

**2. Genre Classification**:
```bash
python classification.py
```

## Results

### N-gram Language Model

| Model | Perplexity |
|---|---|
| Train, Unigram | 3,552 |
| Train, Bigram (Markov) | 216.8 |
| Test, Unigram + Laplace | 3,627 |
| Test, Bigram + Laplace | 14,707 |

The bigram model fits the training set far better, but on the test set it is worse than the unigram model. Most test bigrams are unseen in training, and add-one smoothing over a vocabulary of about 41k words spreads too much probability onto them. Better smoothing (add-k, interpolation, backoff) is the natural next step.

### Genre Classification

| Features | Classifier | Validation Accuracy |
|---|---|---|
| Binary | Naive Bayes | *TBD* |
| Binary | SVM | *TBD* |
| Count | Naive Bayes | *TBD* |
| Count | SVM | *TBD* |
| TF-IDF | Naive Bayes | *TBD* |
| TF-IDF | SVM | *TBD* |


## Dataset

Only `kaggle_movie_train.csv` (`id`, `text`, `genre`) and
`kaggle_movie_test.csv` (`id`, `text`) are used. The metadata and plot summary
files in the archive are not linked to these ids and are ignored.
