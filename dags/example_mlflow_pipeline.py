from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator


def train_model(**context):
    import mlflow
    from sklearn.datasets import load_iris
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

    mlflow.set_experiment("airflow_iris")
    with mlflow.start_run(run_name=context["run_id"]):
        model = LogisticRegression(max_iter=200)
        model.fit(X_train, y_train)
        accuracy = model.score(X_test, y_test)

        mlflow.log_param("max_iter", 200)
        mlflow.log_metric("accuracy", accuracy)
        mlflow.sklearn.log_model(model, "model")

        return {"accuracy": accuracy}


def evaluate(**context):
    result = context["ti"].xcom_pull(task_ids="train")
    if result["accuracy"] < 0.8:
        raise ValueError(f"Accuracy too low: {result['accuracy']}")
    print(f"Model passed evaluation with accuracy={result['accuracy']:.4f}")


default_args = {
    "owner": "airflow",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}

with DAG(
    dag_id="example_mlflow_pipeline",
    description="Train an iris classifier and log it to MLflow",
    default_args=default_args,
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    tags=["mlflow", "example"],
) as dag:
    train = PythonOperator(task_id="train", python_callable=train_model)
    evaluate_task = PythonOperator(task_id="evaluate", python_callable=evaluate)

    train >> evaluate_task
