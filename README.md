# Consumer complaint classification

Sorts consumer complaints into four product categories, using 1.3 million complaint texts from the public [Consumer Complaint Database](https://catalog.data.gov/dataset/consumer-complaint-database).

## Results

Stratified 80/20 split, 262,465 test complaints.

| Model | Accuracy | Macro F1 |
|---|---|---|
| Always predict the largest class | 0.62 | – |
| Naive Bayes | 0.87 | 0.73 |
| Linear SVM | 0.91 | 0.78 |
| **Logistic Regression** | **0.91** | **0.80** |

**Accuracy hides a weak class.** Consumer Loan is under 1% of the data, and Logistic Regression finds only 37% of those complaints:

| Class | Complaints in data | F1 (Logistic Regression) |
|---|---|---|
| Credit reporting | 807,277 | 0.93 |
| Debt collection | 361,923 | 0.85 |
| Mortgage | 133,663 | 0.93 |
| Consumer Loan | 9,461 | 0.47 |

![Confusion matrix for Logistic Regression](Model_Evaluation_Confusion_Matrix-LogisticRegression.png)

## Method

1. Keep complaints that have a text and belong to one of the four categories.
2. Lowercase the text and remove digits, punctuation and extra spaces.
3. Build TF-IDF features (5,000 terms, English stop words removed), fitted on the training set only.
4. Train and compare the three models.

## Run it

```bash
git clone https://github.com/MagbulBasha2/consumer-complaint-classification.git
cd consumer-complaint-classification
pip install pandas numpy scikit-learn matplotlib seaborn notebook
```

Download the full CSV from the link above, save it as `complaints/complaints.csv`, and run `complaint_classification.ipynb`. The database is updated often, so your counts will differ from the September 2025 copy used here.

## Next steps

Use class weights or resampling for Consumer Loan, and check for near-duplicate complaints across the train and test sets.
