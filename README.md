# Cardiovascular Disease Risk Prediction

## Overview
This project applies machine learning algorithms to predict the presence or absence of cardiovascular disease (CVD) based on a patient's medical examination, historical data, and lifestyle choices. 

The original exploratory data analysis (EDA) and model prototyping were conducted in a Jupyter Notebook, which has since been refactored into a modular, production-ready Python pipeline.

## Dataset
The dataset used is the [Cardiovascular Disease dataset from Kaggle](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset/data). It consists of 70,000 records of patient data, including features such as:
* **Objective:** Age, Height, Weight, Gender
* **Examination:** Systolic and Diastolic blood pressure (ap_hi, ap_lo), Cholesterol, Glucose
* **Subjective:** Smoking, Alcohol intake, Physical activity

## ⚙️ Project Structure
```text
cvd-risk-prediction/
│
├── data/                   # Directory for cardio_train.csv (ignored by Git)
├── plots/                  # Generated visual EDA plots
├── src/                    # Source code modules
│   ├── data_cleaning.py    # IQR filtering and feature engineering
│   ├── eda.py              # Visualization generator
│   └── models.py           # Machine learning model architectures
│
├── main.py                 # Main execution pipeline
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation