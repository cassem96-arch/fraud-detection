# Fraud Detection
By Elliot Cassem — Google Cloud Certified Professional Machine Learning Engineer, Microsoft PL-300.

Flag fraudulent transactions in imbalanced data (~2% fraud), where recall/precision matter more than accuracy.

## Data
20,000 synthetic transactions, 2.1% fraud, generated in `train.py` with a fixed seed (fully reproducible, no external download). Saved to `data.csv`.

## Method
- 80/20 train/test split (stratified for classification)
- Two models compared with scikit-learn
- Metrics saved to `metrics.json`, charts in `charts.png`

## Results (test set)
| Model | accuracy | precision | recall | f1 | roc_auc |
|---|---|---|---|---|---|
| logistic_regression | 0.7245 | 0.048 | 0.6429 | 0.0893 | 0.7505 |
| random_forest | 0.9762 | 0.0769 | 0.0119 | 0.0206 | 0.7146 |

![Charts](charts.png)

## Run
```bash
pip install -r requirements.txt
python train.py
```

## Next steps
Tune thresholds/hyperparameters, add cross-validation, try gradient boosting, and test on a real public dataset.
