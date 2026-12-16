# Credit-card fraud detection

By Elliot Cassem — Google Cloud Certified Professional Machine Learning Engineer, Microsoft PL-300.

A card issuer has to decide which transactions to put in front of a reviewer. Fraud is rare, so a rule that calls every transaction legitimate looks accurate and catches nothing. This project asks whether a classical model can rank real card transactions well enough that a small review queue contains many of the frauds.

The model is a random forest, chosen because it had the highest precision-recall AUC on the validation window (0.7873). On the later test window it reaches precision-recall AUC **0.8002** and ROC-AUC **0.9692**. At the cutoff chosen on the validation window to maximize F1 (0.49), it flags 74 of 70,932 test transactions: **68 of 93 frauds**, **6 legitimate transactions**, and **25 missed frauds**. Precision is 0.9189, recall is 0.7312, and F1 is 0.8144.

Calling every test transaction legitimate has accuracy 0.9987. The forest's accuracy at this cutoff is 0.9996. The useful difference is the queue: 68 frauds in 74 alerts, against zero frauds caught by reviewing nothing.

## Business question

Each transaction needs a score and a cutoff. Transactions at or above the cutoff go to review. The cutoff is a capacity choice: a lower cutoff catches more fraud and sends more legitimate transactions to reviewers. Precision, recall, F1, ROC-AUC, and precision-recall AUC describe that choice. The dataset authors recommend precision-recall AUC for this file because fraud is 0.1727% of the downloaded rows.

The scores come from `predict_proba` after class weighting. They are cutoffs on a shifted score, and this project does not treat them as calibrated probabilities.

## Data

The transactions are European card payments from September 2013, published by the Machine Learning Group at Université Libre de Bruxelles (ULB) and Worldline. Features `V1`–`V28` are principal components. `Time` is seconds since the first transaction in the file. `Amount` is the transaction amount. `Class` is 1 for fraud and 0 otherwise. The original merchant, cardholder, and feature names are not in the file.

`train.py` downloads OpenML dataset 1597 (the same public file as Kaggle `mlg-ulb/creditcardfraud`) and checks MD5 `178bcf9bb1f31a3dfe12d0e577884add`. The file is not committed. Redistributing it means following the Open Database License (ODbL) v1.0 and the Database Contents License (DbCL) v1.0:

- https://opendatacommons.org/licenses/odbl/1-0/
- https://opendatacommons.org/licenses/dbcl/1-0/
- https://www.openml.org/d/1597
- https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Please cite Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson, and Gianluca Bontempi, "Calibrating Probability with Undersampling for Unbalanced Classification," IEEE Symposium on Computational Intelligence and Data Mining (CIDM), 2015.

The download has 284,807 rows and 492 frauds (0.1727%). Exact duplicate rows are removed before the split so the same record cannot sit in two windows. That removes 1,081 rows and leaves 283,726 transactions, 473 of them fraud (0.1667%). There are no missing values.

| | Median amount | 95th percentile |
|---|---:|---:|
| Legitimate | 22.00 | 365.00 |
| Fraud | 9.82 | 655.82 |

The typical fraud amount is smaller than the typical legitimate amount. The upper tail of fraud is heavier. Amount by itself is a weak fraud rule.

![Class counts, amount densities, and training-window fraud rate by wrapped hour](artifacts/eda.png)

`Time` runs from 0 to 172,792 seconds, just under two days. The right-hand chart uses the training window only. Hour-bin 2 contains 21 frauds out of 1,573 transactions (1.335%). Hour-bin 10 contains 2 frauds out of 8,246 transactions (0.0243%). Those bins are hours since the first transaction, wrapped every 24 hours. They are not local clock hours.

## Method

Rows are sorted by `Time`. The earliest half trains the models (141,863 rows, 262 frauds, 0.1847%). The next quarter chooses the cutoff and the model (70,931 rows, 118 frauds, 0.1664%). The last quarter is the test window (70,932 rows, 93 frauds, 0.1311%). The test window has one more row than the validation window. The script fits every model and selects one from validation precision-recall AUC before it scores the test window. Two validation rows and one test row share timestamp 139,298 because the cut is by row order.

Model inputs are `V1`–`V28`, `log(1 + Amount)`, and the sine and cosine of the 24-hour wrap of `Time`. The raw `Time` column is not an input, because it increases across the whole file. No feature uses a statistic fit on other rows. The scaler for logistic regression is fit on the training window only.

Imbalance is handled by class weights on the real rows, then by a cutoff chosen on the validation window. The training set is not expanded with synthetic frauds.

| Model | Settings, fixed before the test window |
|---|---|
| Logistic regression | Standardized inputs, `class_weight="balanced"`, L-BFGS, `max_iter=1000`. The published fit converged. |
| Random forest | 200 trees, `max_depth=12`, `min_samples_leaf=5`, `max_features="sqrt"`, `class_weight="balanced_subsample"` |
| Histogram gradient boosting | Learning rate 0.08, at most 300 iterations, early stopping on a stratified 0.1 holdout inside the training window, 15 rounds without improvement, `min_samples_leaf=20`, L2 penalty 0.1, `class_weight="balanced"`. Early stopping halted at iteration 43. |

Every model uses random seed 42. The validation rule for the primary cutoff is: maximize F1, break ties toward higher precision, then toward a higher cutoff. A second cutoff keeps validation recall at or above 0.80 and, among those cutoffs, maximizes precision. The selected model is the one with the highest validation precision-recall AUC.

## Results

Precision, recall, and F1 below use the validation F1 cutoff. ROC-AUC and precision-recall AUC do not depend on that cutoff.

| Model | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Cutoff | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.7484 | 0.6921 | 0.9287 | 0.99 | 0.4586 | 0.7742 | 0.5760 |
| Random forest | 0.7873 | 0.8002 | 0.9692 | 0.49 | 0.9189 | 0.7312 | 0.8144 |
| Histogram gradient boosting | 0.7330 | 0.7381 | 0.9531 | 0.97 | 0.7821 | 0.6559 | 0.7135 |

A no-skill ranking on the test window has precision-recall AUC 0.0013, the fraud prevalence in that window, and ROC-AUC 0.5000. The random forest is the validation winner and also leads the test ranking. The test window was not used to make that choice.

![Test precision-recall curves. Dots mark validation F1 cutoffs](artifacts/pr_curve.png)

![Test ROC curves](artifacts/roc_curve.png)

ROC-AUC is high for all three models. Precision-recall AUC is the comparison that still has room in it: 0.8002 for the forest, 0.7381 for gradient boosting, and 0.6921 for logistic regression, against a no-skill value of 0.0013.

The same cutoff of 0.49 on the validation window gives precision 0.8762, recall 0.7797, and F1 0.8251 (92 true positives, 13 false positives, 26 misses, 105 alerts). On the test window, recall is lower and precision is higher: 68 true positives, 6 false positives, 25 misses, 74 alerts.

![Validation precision, recall, and F1 against the score cutoff](artifacts/threshold_tradeoff.png)

![Test confusion matrix for the random forest at the F1 cutoff](artifacts/confusion_matrix.png)

With 93 test frauds, those rates move when a few rows move. A 1,000-draw bootstrap of the test rows, seed 42, gives a 95% percentile interval of 0.8500 to 0.9733 for precision, 0.6395 to 0.8182 for recall, 0.7437 to 0.8744 for F1, and 0.7148 to 0.8751 for precision-recall AUC. The draws treat transactions as independent, so dependence over time sits outside the interval.

### Why the cutoff is part of the model

Class weighting pushes scores upward. A default cutoff of 0.50 is then a different decision for each model.

| Model | Precision at 0.50 | Recall at 0.50 | Alerts at 0.50 | F1 cutoff | Precision | Recall | Alerts |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.0253 | 0.8710 | 3,196 | 0.99 | 0.4586 | 0.7742 | 157 |
| Random forest | 0.9178 | 0.7204 | 73 | 0.49 | 0.9189 | 0.7312 | 74 |
| Histogram gradient boosting | 0.2098 | 0.8280 | 367 | 0.97 | 0.7821 | 0.6559 | 78 |

The logistic model at 0.50 flags 3,196 test transactions to catch 81 frauds, with 3,115 false positives and 12 misses (F1 0.0493). Its F1 cutoff of 0.99 flags 157 transactions. Gradient boosting at 0.50 flags 367 transactions (F1 0.3348). Its F1 cutoff of 0.97 flags 78. The forest's F1 cutoff landed on 0.49, next to 0.50, so the default cutoff was already close: 73 alerts at 0.50 versus 74 alerts at 0.49.

The recall-oriented forest cutoff is 0.33. On the validation window it has precision 0.8205 and recall 0.8136 (96 true positives, 21 false positives, 22 misses, 117 alerts), which clears the 0.80 recall target. On the test window the same cutoff has precision 0.8182 and recall 0.7742 (72 true positives, 16 false positives, 21 misses, 88 alerts). The target holds on the window where it was chosen and does not hold on the later window.

## Interpretation

For this test window, the F1 cutoff builds a review list of 74 transactions that contains 68 frauds and 6 legitimate purchases. The recall-oriented cutoff builds a list of 88 transactions that contains 72 frauds and 16 legitimate purchases. Which list is better depends on review capacity and on the cost of a missed fraud. Those costs are not in the file, so the project reports both operating points and the counts a cost matrix would use.

Permutation importance on the validation window, five shuffles per column, attributes most of the forest's precision-recall AUC to a few principal components. Shuffling `V14` drops validation precision-recall AUC by 0.061038 on average (standard deviation 0.017641 across the five shuffles). `V12` drops it by 0.038576 and `V4` by 0.035365. `log_amount` drops it by 0.001396. `hour_cos` drops it by 0.000282. Shuffling `hour_sin` changes it by -0.004625, so that column did not help on the validation window. The reported forest still includes the time features. They were part of the pre-specified inputs, and the model was not refit after this check. The principal components do not name a merchant, channel, or cardholder behavior a reviewer can act on.

![Validation permutation importance for the random forest](artifacts/feature_importance.png)

## Limitations

The file covers two days in September 2013. The test window is the last part of those two days, so this is a test of the next hours in the same file, not of a later month or another portfolio. Principal components hide the original fields. There is no cardholder history, device, or merchant id to score.

Ninety-three test frauds make the rates sensitive to a handful of transactions, which is what the bootstrap interval shows. Duplicate removal treats exact copies as redundant records. The class-weighted scores are not probabilities. A production queue would also need a monitored cost tradeoff, a drift check, and a way to explain an alert in the original features.

## Reproduce

The published `artifacts/metrics.json` and charts come from one run of `train.py` with the pins in `requirements.txt`. End-to-end runtime for that run, with the dataset already cached, was 85.7529 seconds.

```bash
pip install -r requirements.txt
python train.py
```

The script downloads the OpenML file into `data/` on first use, skips the download when the MD5 matches, and overwrites `artifacts/`. `data/` is gitignored.
