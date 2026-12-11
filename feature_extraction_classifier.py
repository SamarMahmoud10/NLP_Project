# ===== 1. Imports =====
import pandas as pd
import matplotlib.pyplot as plt
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

# ===== 2. Download NLTK resources =====
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")

# ===== 3. Load data =====
train = pd.read_csv("kaggle_movie_train.csv")

# ===== 4. Preprocessing (same steps as movie_genre_nlp.py) =====
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

def preprocess(text):
    tokens = word_tokenize(text.lower())                    # tokenization (lowercase)
    tokens = [t for t in tokens if t not in stop_words]     # stop words removal
    tokens = [t for t in tokens if t.isalpha()]             # remove punctuation and numbers
    return " ".join(stemmer.stem(t) for t in tokens)        # stemming

train["final_text"] = train["text"].apply(preprocess)

# ===== 5. Train / Validation split =====
# The test file has no labels, so we evaluate on a part of the training data.
X_train, X_val, y_train, y_val = train_test_split(
    train["final_text"], train["genre"],
    test_size=0.2, stratify=train["genre"], random_state=42
)

# ===== 6. Feature extraction techniques =====
features = {
    "Binary": CountVectorizer(binary=True),   # 1 if the word exists, else 0
    "Count": CountVectorizer(),               # how many times the word appears
    "TF-IDF": TfidfVectorizer(),              # frequency weighted by word rarity
}

# ===== 7. Classifiers =====
classifiers = {
    "Naive Bayes": MultinomialNB(),
    "SVM": LinearSVC(),
}

# ===== 8. Train and evaluate every combination =====
best_acc = 0
for f_name, vectorizer in features.items():
    X_train_vec = vectorizer.fit_transform(X_train)   # learn vocabulary from train only
    X_val_vec = vectorizer.transform(X_val)

    for c_name, clf in classifiers.items():
        clf.fit(X_train_vec, y_train)
        pred = clf.predict(X_val_vec)
        acc = accuracy_score(y_val, pred)
        print(f"{f_name:7} + {c_name:12} -> accuracy = {acc:.4f}")

        if acc > best_acc:
            best_acc, best_name, best_pred = acc, f"{f_name} + {c_name}", pred

# ===== 9. Best model: classification report + confusion matrix =====
print("\nBest model:", best_name, "| accuracy =", round(best_acc, 4))
print(classification_report(y_val, best_pred, zero_division=0))

ConfusionMatrixDisplay.from_predictions(
    y_val, best_pred, xticks_rotation=45, cmap="Blues", colorbar=False
)
plt.title("Confusion Matrix - " + best_name)
plt.tight_layout()
plt.show()