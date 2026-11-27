# Titanic Survival Prediction

A tabular classification case study using the historical Titanic passenger dataset. The local baseline compares logistic regression with the majority class.

```sh
python -m pip install -r requirements.txt
python baseline.py
```

The benchmark fits numeric imputation, scaling, and categorical encoding inside the training pipeline. Reported metrics come from a stratified split of the labeled `train.csv`. The competition `test.csv` has no labels.

[Titanic.ipynb](Titanic.ipynb) contains exploratory visualizations and a broader comparison using PyCaret and grid search. Start with the baseline for reproducible accuracy and F1.

## Example result

On the bundled holdout, logistic regression achieved **80.4% accuracy and 0.724 F1**. The majority-class accuracy was **61.5%**.
