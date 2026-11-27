from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

data = pd.read_csv(Path(__file__).with_name('train.csv'))
numeric = ['Age', 'Fare', 'SibSp', 'Parch']
categorical = ['Pclass', 'Sex', 'Embarked']
features = data[numeric + categorical]
target = data['Survived']
train_x, test_x, train_y, test_y = train_test_split(features, target, test_size=.2, random_state=42, stratify=target)
preprocess = ColumnTransformer([
    ('numeric', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), numeric),
    ('categorical', make_pipeline(SimpleImputer(strategy='most_frequent'), OneHotEncoder(handle_unknown='ignore')), categorical),
])
for name, model in {
    'majority class': DummyClassifier(strategy='most_frequent'),
    'logistic regression': make_pipeline(preprocess, LogisticRegression(max_iter=1000)),
}.items():
    model.fit(train_x, train_y)
    predicted = model.predict(test_x)
    print(f'{name:22} accuracy {accuracy_score(test_y, predicted):.3f} | F1 {f1_score(test_y, predicted):.3f}')
