# MLOps Pipeline using Airflow and MLflow

This project implements an end-to-end machine learning pipeline using Apache Airflow and MLflow.

## Pipeline Steps

1. Data ingestion
2. Data validation
3. Handling missing values
4. Feature engineering
5. Encoding categorical variables
6. Model training
7. Model evaluation
8. Branching logic for model approval

## Technologies Used

- Apache Airflow
- MLflow
- Scikit-learn
- Pandas

## Running the Pipeline

Start Airflow:

airflow standalone

Open Airflow UI:

http://localhost:8080

Trigger DAG:

mlops_pipeline

Start MLflow UI:

mlflow ui

Open:

http://localhost:5000

## Dataset

Titanic dataset from Kaggle.

## Results

Best model achieved accuracy of 0.84
.
