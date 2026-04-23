# Online Purchasing Behavior Prediction using Logistic Regression

## Project Overview
This project analyzes consumer survey data to predict whether a person has made an online purchase using Logistic Regression.

The goal is to identify patterns in online shopping behavior and build a simple machine learning classification model based on user responses.

## Dataset
The dataset was collected through an online questionnaire and includes variables related to:
- age
- gender
- income
- online purchase behavior
- other survey-based responses

The target variable is:

`A keni kryer ndonje here blerje online?`

where:
- `po` = 1
- `jo` = 0

## Methods Used
- Data cleaning
- Handling missing values
- Encoding categorical variables
- Logistic Regression
- Class imbalance handling with `class_weight="balanced"`
- Model evaluation with:
  - Accuracy
  - Confusion Matrix
  - Classification Report

## Technologies
- Python
- Pandas
- Scikit-learn

## Results
The dataset was imbalanced, with many more positive responses than negative ones.  
To improve the model, class balancing was applied.

Final model performance:
- Accuracy: `0.90`

Example confusion matrix:
```text
[[1 0]
 [1 8]]