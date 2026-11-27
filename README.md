# Titanic Survival Classification

Compares a reproducible classification pipeline with a majority-class baseline on labeled historical data.

[Run the project](#quick-start) · [Verification](#verification) · [Files](#repository-map)

| | |
| --- | --- |
| Stack | Python · scikit-learn · PyCaret notebook |
| Entry point | [`baseline.py`](baseline.py) |
| Focus | classification · scikit-learn · titanic · supervised-learning |

## How it works

`Passenger data → stratified split → imputation and encoding → classification → accuracy and F1`

## Quick start

```sh
python -m pip install -r requirements.txt
python baseline.py
```

The benchmark fits numeric imputation, scaling, and categorical encoding inside the training pipeline. Reported metrics come from a stratified split of the labeled `train.csv`. The competition `test.csv` has no labels.

[Titanic.ipynb](Titanic.ipynb) contains exploratory visualizations and a broader comparison using PyCaret and grid search. Start with the baseline for reproducible accuracy and F1.

## Verification

Logistic regression achieved 80.4% accuracy and F1 0.724 on the bundled holdout.

## Repository map

| Path | Purpose |
| --- | --- |
| [`baseline.py`](baseline.py) | Reproducible evaluation |
| [`Titanic.ipynb`](Titanic.ipynb) | EDA and model searches |
| [`train.csv`](train.csv) | Labeled data |
| [`test.csv`](test.csv) | Unlabeled competition data |

## Scope

The separate competition test CSV has no labels. Published metrics refer to the local labeled holdout.
