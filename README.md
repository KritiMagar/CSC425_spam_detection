# CSC 425 Term Project: SMS Spam Detection

A practical machine learning project evaluating text classifiers to automatically filter spam messages.

---

## 1. Team Member Information
* **Name:** Kriti
* **Project Type:** Individual Project
* **Course:** CSC 425 – Artificial Intelligence

I am responsible for the full pipeline: data preprocessing, building and tuning the models, tracking experiments, and completing all project milestones and reports.

---

## 2. Project Description
The goal of this project is to build an AI text classifier that takes an incoming SMS message and predicts whether it is:
* **Ham:** A legitimate, personal message
* **Spam:** Unsolicited advertising, scam, or phishing attempt

Spam messages waste time and pose security risks. The challenge here is not just achieving high overall accuracy, but ensuring high precision so legitimate personal texts are never falsely marked as spam.

### Approach
1. **Feature Extraction:** Convert raw text into numerical feature vectors using `TfidfVectorizer` and 5 structural SMS metadata features (`length`, `digits`, `upper_ratio`, `has_money`, `has_link_or_code`) 
2. **Baseline Model:** Multinomial Naive Bayes.
3. **Comparison Models:** Logistic Regression and Linear SVM (`LinearSVC`).
4. **Evaluation:** Compare models using accuracy, precision, recall, F1-score, Precision-Recall curves, and confusion matrices.

---

## 3. Dataset & Resources
* **Dataset Name:** SMS Spam Collection Dataset
* **Source:** UCI Machine Learning Repository / Kaggle
* **Size:** 5,572 labeled English SMS messages(5,169 unique after deduplication)
  * **Ham:** 4,825 messages (~86.6%)[Cleaned: 4,516 messages (87.37%)]
  * **Spam:** 747 messages (~13.4%)[Cleaned: 653 messages (12.63%)]
* **Key Tools:** Python, Google Colab, Scikit-learn, Pandas

---
## 4. Milestone 2: Data Preprocessing & Baseline Prototype

* **Dataset**: Cleaned UCI SMS Spam Collection (5,169 unique messages after dropping 403 duplicates).
* **Preprocessing**: Stratified 80/20 train/test split, lowercasing, English stop words removal, and TF-IDF vectorization (max 3,000 features)
* **Models Evaluated**:
  * `DummyClassifier` (baseline floor): 87.33% Accuracy, 0.00% F1-score
  * `MultinomialNB` (working prototype): 97.39% Accuracy, 100.00% Precision, 79.39% Recall, 88.51% F1-score
* **Key Findings**: Zero false positives on test data (100% precision); full pipeline verified end-to-end on sample messages.

  ---
## 5. Milestone 3: Logistic Regression & Threshold Tuning

- **Model & Tuning**: Trained `LogisticRegression` on the 3,000 TF-IDF features and swept probability thresholds from 0.50 down to 0.20.
- **Results**:
  - `LogisticRegression` (Default 0.50): 95.94% Accuracy, 97.85% Precision, 69.47% Recall, 81.25% F1-score
  - `LogisticRegression` (Tuned 0.25): 97.39% Accuracy, 91.94% Precision, 87.02% Recall, 89.41% F1-score
- **Key Findings**: Lowering the cutoff to 0.25 fixed low spam probability scores caused by class imbalance, catching 114/131 spam messages (12 more than Naive Bayes) while keeping false positives low (10/903 ham).

## 6. Milestone 4: Validation Split, Structural Features & Final Evaluation
- **Leakage-Free Validation & Feature Engineering:** Partitioned the 4,135 training messages into 3,308 train-sub and 827 validation messages, and combined the 3,000 TF-IDF features with 5 normalized structural metadata features (3,005 total features).
- **Final Test Set Results (1,034 Untouched Test Messages):**
  - `MultinomialNB` (TF-IDF + Structural): 98.65% Accuracy, 96.80% Precision, 92.37% Recall, 94.53% F1-score (121/131 spam caught, 4/903 blocked ham)
  - `LinearSVC` (`C=1.0`, TF-IDF + Structural): **98.84% Accuracy**, **98.37% Precision**, **92.37% Recall**, **95.28% F1-score** (121/131 spam caught, 2/903 blocked ham)
  - `LogisticRegression` (`C=5.0`, Threshold 0.40, TF-IDF + Structural): 98.45% Accuracy, 98.32% Precision, 89.31% Recall, 93.60% F1-score (117/131 spam caught, 2/903 blocked ham)
- **Key Findings:** Adding structural SMS metadata raised Precision-Recall Average Precision from 0.962 to 0.984, caught 10 disguised spam messages missed in Milestone 3, and reduced blocked legitimate messages by 80% (from 10 down to 2). 
