# Credit Card Fraud Detection with PyOD AutoEncoder

Hands-On Assignment 4 — Amit Yadav

## Run the experiment

Use Python 3.10–3.12. In the project directory, run:

```bash
python -m pip install -r requirements.txt
python fraud_detection.py
```

The script downloads the assigned Kaggle dataset automatically if creditcard.csv is not present. Alternatively, download and extract it from https://www.kaggle.com/datasets/whenamancodes/fraud-detection and put creditcard.csv beside the script.

For a quicker test, use:

```bash
python fraud_detection.py --epochs 3 --train-rows 15000
```

The model fits an unlabeled training sample, with a separate standardized test set. The reconstruction error is used as an anomaly score. Class labels are kept out of model fitting and used to stratify the split and evaluate predictions. The fixed contamination setting represents an assumed 0.2% anomaly rate.

Outputs: `outputs/metrics.json` and `outputs/experiment_output.png`. Inspect the printed precision, recall, F1, ROC-AUC, average precision and confusion matrix. Accuracy alone is not informative for highly imbalanced fraud data.

Do not upload the raw CSV, credentials or virtual environment to GitHub.

## References
- https://pyod.readthedocs.io/en/latest/pyod.models.html#module-pyod.models.auto_encoder
- https://www.kaggle.com/datasets/whenamancodes/fraud-detection
