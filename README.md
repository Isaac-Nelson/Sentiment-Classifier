# Sentiment Classifier: Amazon Health & Personal Care Reviews

A machine learning model that reads an Amazon product review and predicts whether it is **positive or negative**. It is built with a TF-IDF + Linear SVM pipeline in scikit-learn and trained on 390,000+ real customer reviews.

**Results:** 96.4% accuracy and 0.949 macro F1 on 78,000 held-out reviews. It outperforms the course's advanced benchmark model and catches 93.2% of negative reviews.

![Macro F1: our models vs. baselines](images/macro_f1_comparison.png)

---

## Highlights

- **Step-by-step improvement:** macro F1 went from 0.891 (basic baseline) to 0.913 (first model), then 0.946 (tuning round 1), then **0.949** (final model).
- **Biggest single gain:** keeping words like *"not"* and *"never"* that standard text cleanup throws away. Without them, "good" and "not good" look the same to the model.
- **Honest evaluation:** 20,909 duplicate reviews were removed before splitting, so the model is only ever tested on reviews it has never seen.
- **Interpretable:** the model's learned weights show exactly which words and phrases drive each prediction.

## Dataset

- **Source:** `Health_and_Personal_Care.jsonl` from the [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) dataset (not included in this repo because of its size)
- **Fields used:** `title`, `text`, `rating`, `verified_purchase`
- **Labels:** 1–2 stars → Negative (0), 4–5 stars → Positive (1), 3 stars → dropped

| Step | Reviews |
| --- | --- |
| Raw reviews | 494,121 |
| Verified purchases only | 445,072 |
| After removing duplicates | 424,163 |
| After dropping 3-star reviews | 391,507 |
| Train / test (80/20, stratified) | 313,205 / 78,302 |

The data is imbalanced: 77.6% positive and 22.4% negative. A model that always guessed "positive" would score 77.6% accuracy, so **macro F1** is the main metric, and the SVM uses `class_weight="balanced"`.

## Approach

1. **Clean:** keep verified purchases only, combine each review's title and text, remove duplicates, and drop 3-star reviews.
2. **Vectorize:** TF-IDF turns each review into weighted word and phrase features. It sits inside the scikit-learn `Pipeline`, so the test set never leaks into training.
3. **Classify:** a Linear SVM, which suits text data with hundreds of thousands of sparse features. It trains fast and is easy to interpret.
4. **Tune:** two rounds of 5-fold cross-validated grid search (50 configurations, 250 fits), scored on macro F1.

| Round | What was tuned | Best CV macro F1 |
| --- | --- | --- |
| Initial | Defaults: English stop words removed, unigrams + bigrams, C = 1.0 | 0.9130 |
| Round 1 | Stop words, n-gram range, C | 0.9459 |
| Round 2 | Trigrams, `min_df`, `sublinear_tf`, C | **0.9482** |

**Final configuration:** stop words kept, unigrams to trigrams, `min_df=2`, `sublinear_tf=True`, `C=1.0`.

## Results (test set)

| Model | Accuracy | Negative F1 | Negative Recall | Positive Precision | Macro F1 |
| --- | --- | --- | --- | --- | --- |
| Basic baseline | 0.9282 | 0.8270 | 0.7972 | 0.9454 | 0.8909 |
| Initial model | 0.9388 | 0.8646 | 0.8708 | 0.9625 | 0.9125 |
| Round 1 model | 0.9622 | 0.9171 | 0.9308 | 0.9798 | 0.9463 |
| **Final model** | **0.9644** | **0.9215** | **0.9325** | **0.9803** | **0.9492** |
| Advanced baseline | 0.9651 | 0.9179 | 0.9063 | 0.9745 | 0.9479 |

The final model beats the advanced baseline on macro F1, negative F1, negative recall and positive precision. The trade-off is slightly more false alarms: 2.6% of positive reviews are flagged as negative, compared with 1.9% for the baseline. For this problem that trade is worth it. A missed negative review means missing feedback that could improve a product.

![Final model confusion matrix](images/confusion_matrix.png)

*Note: the baselines were evaluated on 91,435 reviews that likely included duplicates. This model's test set has no duplicates, so the comparison is close but not exactly one-to-one, and if anything it is harder for this model.*

## What the Model Learned

| Most negative | Most positive |
| --- | --- |
| two stars | great |
| not | perfect |
| one star | good |
| disappointed | love |
| terrible | five stars |
| not worth | amazing |
| not good | works |
| useless | not bad |
| doesn work | excellent |

The model learned negation on its own. "Good" is a top positive word, but "not good" is a top negative phrase, and "not bad" is a top positive phrase.

## Where It Struggles

Most remaining errors are **2-star and 4-star reviews**, which mention both good and bad points. Common failure patterns:

- **Mixed reviews:** "Works well, but does not last very long" (4 stars, predicted negative)
- **Change over time:** "Was amazing. Quality has changed." (1 star, predicted positive)
- **Positive negation:** "More lemon like than fishy… Not like fish" (5 stars, predicted negative)
- **Sarcasm and noise:** emoji-heavy or typo-filled reviews

A word-based model can't capture tense, sarcasm or reviews whose text doesn't match the star rating. Those cases would need a context-aware model such as a transformer.

## How to Run

```bash
git clone https://github.com/Isaac-Nelson/sentiment-classifier.git
cd sentiment-classifier
pip install pandas numpy scikit-learn matplotlib jupyter
```

1. Download `Health_and_Personal_Care.jsonl` from [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) and place it in a `dataset/` folder.
2. Run the notebook:

```bash
jupyter notebook sentiment_classifier.ipynb
```

The two grid searches take a while (250 model fits), so expect the full notebook to run for some time.

## Tech Stack

Python · pandas · NumPy · scikit-learn · Matplotlib · Jupyter

## Authors

Isaac Nelson and Gage Boullosa. Originally built as the final project for CS 345 (Machine Learning Foundations and Practice) at Colorado State University.
