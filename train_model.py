import pandas as pd
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

print("Loading dataset...")

# LOAD DATASET
data = pd.read_csv("news.csv")

# Ensure labels are uppercase
data["label"] = data["label"].str.upper()

X = data["text"]
y = data["label"]

# TF-IDF (IMPORTANT CHANGE)
tfidf = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1,2),
    max_df=0.85
)

X_tfidf = tfidf.fit_transform(X)

print("TF-IDF completed")

# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# MODEL TRAINING (BEST FOR TEXT)
model = LogisticRegression(
    class_weight="balanced",
    solver="liblinear"
)

model.fit(X_train, y_train)

print("Model trained successfully")

# ACCURACY
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
accuracy_percent = round(accuracy * 100, 2)

print("Model Accuracy:", accuracy_percent, "%")

# SAVE FILES
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(tfidf, open("tfidf.pkl", "wb"))
pickle.dump(accuracy_percent, open("accuracy.pkl", "wb"))

print("Saved model + tfidf + accuracy")
