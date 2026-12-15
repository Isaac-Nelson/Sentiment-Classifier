import pandas as pd

data_path = "dataset/Health_and_Personal_Care.jsonl"

# Clean dataset
df = pd.read_json(data_path, lines=True)
df = df.query("verified_purchase == True")
df["text"] = df["title"].fillna("") + " " + df["text"].fillna("")
df = df[["text", "rating"]]

pos_df = df.query("rating == 4 or rating == 5")
neg_df = df.query("rating == 1 or rating == 2")

pos_df["sentiment"] = 1
neg_df["sentiment"] = 0

# Combine and Shuffle Rows
combined_df = pd.concat([pos_df, neg_df], ignore_index=True)
combined_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)

X = combined_df['text']
y = combined_df['sentiment']

from sklearn.model_selection import train_test_split

# Split into train/test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

# Create Pipeline for Linear SVM
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1, 2))),
    ('svm', LinearSVC(class_weight="balanced", random_state=42, dual=False))
])
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)

from sklearn.metrics import accuracy_score, classification_report

print(f"Overall Accuracy: {accuracy_score(y_test, y_pred):.2%}\n")
print("--- Evaluation Report ---")
print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive'],digits=4))

from sklearn.model_selection import cross_val_score

# Cross-Validation
# This takes a while, so if it sucks enable n_jobs
cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring='f1_macro', n_jobs=-1)

print(f"Fold scores: {cv_scores.round(4)}")
print(f"Mean macro-F1: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

from sklearn.model_selection import GridSearchCV

# Set Up and Run Grid Search to Tune Hyperparameters
param_grid = {'tfidf__stop_words': [None, 'english'], # Removes common English words
              'tfidf__ngram_range': [(1, 1), (1, 2)], # Single words only
              'svm__C': [0.1, 0.5, 1.0],
              }

grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1_macro', n_jobs=-1, verbose=1)
grid.fit(X_train, y_train)

print(f"Best macro-F1: {grid.best_score_:.4f}  (baseline: 0.9130)")
print(f"Best params: {grid.best_params_}")


from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Confusion Matrix
best_model = grid.best_estimator_
y_pred_best = best_model.predict(X_test)

print("---- Tuned Model: Test Set ----")
print(classification_report(y_test, y_pred_best, target_names=['Negative', 'Positive']))

ConfusionMatrixDisplay.from_predictions(y_test, y_pred_best, normalize='true', values_format='.1%', cmap='Blues')

plt.title("Sentiment Confusion Matrix")
plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches='tight')
plt.show()
