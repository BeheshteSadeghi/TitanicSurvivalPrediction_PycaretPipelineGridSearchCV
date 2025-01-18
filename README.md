## Titanic Survival Prediction 

### The focus of this project is on Data Cleaning, Data Analysis, Gaining an insight from Pycaret Classification tool over best ML algorithms, hyperparameter tuning through GridSearchCV for top ML algorithms and generating Pipeline for the best algorithm.

### After applying Pycaret Classificaiton over the cleaned data, top models are selected for hyper-parameter tuning through GridSearchCV tool:
#### 1. LightGBM Classifier
#### 2. Gradient Boosting Classifier
#### 3. Ridge Classifier
#### 4. RandomForest Classifier
#### 5. Decision Tree Classifier
#### 6. Logistic Regression
#### 7. XGB Classifier
#### 8. SVM Classifier
#### 9. KNeighbors Classifer

### Then the performance of these models are compared together based on R2Score and RMSE factors.
### The best model (DecisionTree Classifier) is then used to create a pipeline.
### After repeating the prerocessing steps for test dataset accordingly like scaling, OneHotEncoding, managing missing data;
### the pipeline is applied over the finalized test dataset and the predicted values are compared with the actual values from test dataset.
