from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from datetime import datetime

DATA_PATH = "/mnt/c/MSAI/4thsem/mlops_assignment/data/titanic.csv"

def data_ingestion(ti):
    import pandas as pd
    df = pd.read_csv(DATA_PATH)
    print("Dataset shape:", df.shape)
    print("Missing values:\n", df.isnull().sum())

    ti.xcom_push(key="data_path", value=DATA_PATH)


def data_validation(ti):
    import pandas as pd
    path = ti.xcom_pull(key="data_path")
    df = pd.read_csv(path)

    age_missing = df["Age"].isnull().mean()
    emb_missing = df["Embarked"].isnull().mean()

    print("Age missing %:", age_missing)
    print("Embarked missing %:", emb_missing)

    if age_missing > 0.30 or emb_missing > 0.30:
        raise ValueError("Too many missing values!")


def handle_missing(ti):
    import pandas as pd
    path = ti.xcom_pull(key="data_path")
    df = pd.read_csv(path)

    df["Age"].fillna(df["Age"].median(), inplace=True)
    df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

    df.to_csv("/tmp/clean.csv", index=False)
    ti.xcom_push(key="clean_data", value="/tmp/clean.csv")


def feature_engineering(ti):
    import pandas as pd
    path = ti.xcom_pull(key="clean_data")
    df = pd.read_csv(path)

    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    df.to_csv("/tmp/feature.csv", index=False)
    ti.xcom_push(key="feature_data", value="/tmp/feature.csv")


def encoding(ti):
    import pandas as pd
    path = ti.xcom_pull(key="feature_data")
    df = pd.read_csv(path)

    df = pd.get_dummies(df, columns=["Sex","Embarked"], drop_first=True)

    df.drop(["Name","Ticket","Cabin","PassengerId"], axis=1, inplace=True)

    df.to_csv("/tmp/encoded.csv", index=False)
    ti.xcom_push(key="encoded_data", value="/tmp/encoded.csv")


def train_model(ti):
    import mlflow
    import mlflow.sklearn
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    path = ti.xcom_pull(key="encoded_data")
    df = pd.read_csv(path)

    X = df.drop("Survived", axis=1)
    y = df["Survived"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    mlflow.start_run()

    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    print("Accuracy:", acc)
    print("Precision:", prec)
    print("Recall:", rec)
    print("F1 Score:", f1)


    mlflow.log_param("model", "LogisticRegression")

    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("precision", prec)
    mlflow.log_metric("recall", rec)
    mlflow.log_metric("f1_score", f1)

    mlflow.sklearn.log_model(model, "model")

    mlflow.end_run()

    ti.xcom_push(key="accuracy", value=acc)

def branching(ti):
    from sklearn.metrics import accuracy_score
    acc = ti.xcom_pull(key="accuracy")

    if acc >= 0.80:
        return "register_model"
    else:
        return "reject_model"


def register_model():
    print("Model approved and registered.")


def reject_model():
    print("Model rejected due to low accuracy.")


default_args = {
    "owner":"airflow",
    "start_date":datetime(2024,1,1),
    "retries":2
}

with DAG(
    "mlops_pipeline",
    default_args=default_args,
    schedule_interval=None,
    catchup=False
) as dag:

    t1 = PythonOperator(task_id="data_ingestion", python_callable=data_ingestion)

    t2 = PythonOperator(task_id="data_validation", python_callable=data_validation)

    t3 = PythonOperator(task_id="handle_missing", python_callable=handle_missing)

    t4 = PythonOperator(task_id="feature_engineering", python_callable=feature_engineering)

    t5 = PythonOperator(task_id="encoding", python_callable=encoding)

    t6 = PythonOperator(task_id="train_model", python_callable=train_model)

    t7 = BranchPythonOperator(task_id="branching", python_callable=branching)

    t8 = PythonOperator(task_id="register_model", python_callable=register_model)

    t9 = PythonOperator(task_id="reject_model", python_callable=reject_model)

    t1 >> t2 >> [t3, t4]
    t3 >> t5
    t4 >> t5
    t5 >> t6 >> t7
    t7 >> [t8, t9]