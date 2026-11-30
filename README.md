# Linear Models & Performance Metrics from Scratch

Linear regression, a linear classifier and a full set of evaluation metrics, all implemented with **NumPy only**. scikit-learn is used just for loading datasets, splitting/scaling and for independently validating the results.

## What's inside
- **Metrics** (`metrics.py`): MAE, MSE, RMSE, MedAE, R², confusion matrix, accuracy, precision / recall / F1 (binary, macro, micro, weighted), ROC curve and AUC
- **Linear regression** (`linear_regression.py`): closed-form solution via `np.linalg.solve` and batch gradient descent
- **Linear classifier** (`linear_classifier.py`): `f(x) = Wx + b` trained with least squares (`np.linalg.lstsq`)
- **Experiments** (`experiments.py`): learning-rate study, feature scaling, threshold analysis and ROC/AUC
- **Tests** (`test_metrics.py`): lecture examples and random data compared against scikit-learn (35 passing checks)

## Key results
| Task | Dataset | Result |
|---|---|---|
| Regression, BMI only | Diabetes | R² = 0.2334 |
| Regression, all 10 scaled features (closed form) | Diabetes | R² = 0.4526 |
| Regression, gradient descent | Diabetes | R² = 0.4545 |
| Linear classifier | Digits | accuracy 0.9389, macro F1 0.9378 |
| Threshold 0.5 | Breast cancer | precision 1.00, recall 0.905, F1 0.95 |
| ROC / AUC (own implementation, matches scikit-learn) | Breast cancer | AUC = 0.9970 |

Observations:
- Feature scaling lets gradient descent converge for learning rates between 0.01 and 0.5; rates of 1.0 and above diverge.
- Compared with KNN on Digits, the linear model is less accurate (≈ 0.94 vs ≈ 0.99) but far cheaper at prediction time and stores far fewer parameters (650 vs 91,968 values).
- Lowering the decision threshold to 0.3 raises recall to 1.0 at the cost of some false positives, which matters in screening scenarios.

| ROC curve | Learned digit templates |
|---|---|
| ![ROC](results/roc_curve.png) | ![Templates](results/weight_templates.png) |

![Loss curves](results/loss_curves_lr.png)

## Getting started
```bash
git clone https://github.com/Mohad49/linear-models-from-scratch.git
cd linear-models-from-scratch
pip install -r requirements.txt
python test_metrics.py
python experiments.py 2.2    # also: 2.3, 3, 4
```
The notebook `main.ipynb` walks through every experiment.

## Tech stack
Python · NumPy · scikit-learn (data and validation only) · Matplotlib · Jupyter

## Context
Coursework for the Artificial Intelligence / Machine Learning course (AI Engineering, OSTİM Technical University).

## Author
Mohammad Abu Odeh · [GitHub](https://github.com/Mohad49)
