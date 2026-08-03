# Stroke Prediction Using Machine Learning

This project builds an end-to-end machine learning pipeline to predict stroke risk from clinical and demographic patient data. It was developed for the M505B *Intro to AI and Machine Learning* module at GISMA University of Applied Sciences using the Stroke Prediction Dataset from Kaggle.[1]

## Overview

The goal of the pipeline is to support early stroke-risk screening by classifying patients into two outcomes: `stroke = 1` and `stroke = 0`. The workflow covers data loading, exploration, preprocessing, feature engineering, model training, hyperparameter tuning, and evaluation on an unseen test set.[1]

## Dataset

- **Source:** [Stroke Prediction Dataset on Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) [1]
- **Rows:** 5,110 patient records.[2][3]
- **Target variable:** `stroke` (binary classification).[3]
- **Key features:** age, hypertension, heart disease, average glucose level, BMI, gender, work type, residence type, smoking status, and marital status.[2]

## Business Problem

Stroke is one of the leading causes of death and long-term disability, so identifying high-risk patients early can help healthcare providers intervene before severe complications occur.[4] This pipeline is designed as a decision-support tool that can help clinics prioritise patients for additional screening based on routine health information.[4]

## Pipeline Steps

### 1. Data Collection

The dataset is downloaded directly from Kaggle and loaded into a pandas DataFrame for analysis.[1]

### 2. Data Exploration

Exploratory analysis is used to inspect feature distributions, class imbalance, and missing values. The dataset contains a strong imbalance in the target variable, with stroke cases representing only a small minority of observations, which makes model evaluation more challenging.[5][3]

### 3. Data Preprocessing

Preprocessing includes:

- Removing the `id` column because it has no predictive value.
- Handling missing values in `bmi`.
- Splitting the data into training and test sets.
- Preserving class proportions using stratified splitting.

### 4. Feature Engineering

The pipeline uses a `ColumnTransformer` to process mixed data types:

- **Numeric features** are scaled using `StandardScaler`.
- **Categorical features** are encoded using `OneHotEncoder`.

This ensures all features are in a machine-learning-ready format and prevents large-scale numeric variables from dominating model behaviour.[6][7]

### 5. Imbalance Handling

Because stroke cases are rare, the pipeline applies **SMOTE** to the training data within the modelling pipeline. This synthetic oversampling approach helps the model learn more effectively from the minority class while reducing the risk of simply predicting the majority class.[5]

### 6. Model Training

Three classification models are compared:

- K-Nearest Neighbours (KNN)
- Decision Tree
- XGBoost

Each model is trained inside an `ImbPipeline` that combines preprocessing, SMOTE, and classification into one reproducible workflow.

### 7. Hyperparameter Tuning

`GridSearchCV` is used with cross-validation to search multiple hyperparameter combinations for each model. Model selection is based on **F1-score** instead of raw accuracy because the dataset is imbalanced and stroke detection requires balancing precision with recall.[5][8]

### 8. Model Evaluation

The best model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- AUC-ROC

In this project, recall for the positive class is especially important because missing a real stroke case is more serious than generating a false alarm.[8]

## Results Summary

The final tuned model achieved useful predictive performance on the held-out test set, with a trade-off between overall accuracy and minority-class detection. The evaluation showed that stroke prediction is difficult because the positive class is rare, but the pipeline still achieved meaningful discriminative ability as reflected by the AUC-ROC score and confusion matrix analysis.

## Key Insights

- Age, glucose level, BMI, hypertension, and heart disease are among the most informative predictors of stroke risk.[4][9]
- Accuracy alone is misleading for this dataset because a model can score highly while failing to detect stroke patients.[5]
- F1-score, recall, and AUC-ROC provide a more realistic assessment of model quality for rare-event healthcare classification.[5][8]

## Project Structure

```bash
.
├── Stroke Prediction using Machine Learning.ipynb
└── README.md
```

## Technologies Used

- Python
- pandas
- scikit-learn
- imbalanced-learn
- XGBoost
- matplotlib
- seaborn
- kagglehub

## How to Run

1. Clone the repository.
2. Install the required Python libraries.
3. Open the notebook in Jupyter Notebook or Google Colab.
4. Run the cells in order.
5. Review the final model evaluation and conclusions.

## Conclusion

This project demonstrates a complete machine learning pipeline for stroke prediction using real clinical data. It shows how preprocessing, class balancing, feature transformation, model comparison, and robust evaluation can be combined into a practical healthcare-oriented ML workflow. The model is best viewed as a screening aid that supports medical professionals rather than replacing clinical judgement.[4]
