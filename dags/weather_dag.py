import json
import os
from datetime import datetime

import pandas as pd
import requests
from joblib import dump

from airflow import DAG
from airflow.models import Variable
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago
from airflow.utils.task_group import TaskGroup

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeRegressor


RAW_FILES_DIR = '/app/raw_files'
CLEAN_DATA_DIR = '/app/clean_data'
MODEL_PATH = os.path.join(CLEAN_DATA_DIR, 'best_model.pickle')


# ---------------------------------------------------------------------------
# Task (1) — fetch weather data from OpenWeather and dump it as JSON
# ---------------------------------------------------------------------------
def fetch_weather_data():
    api_key = Variable.get('openweather_api_key')
    cities = Variable.get('cities', deserialize_json=True)

    payload = []
    for city in cities:
        response = requests.get(
            'https://api.openweathermap.org/data/2.5/weather',
            params={'q': city, 'appid': api_key},
            timeout=10,
        )
        response.raise_for_status()
        payload.append(response.json())

    filename = datetime.utcnow().strftime('%Y-%m-%d %H:%M') + '.json'
    os.makedirs(RAW_FILES_DIR, exist_ok=True)
    with open(os.path.join(RAW_FILES_DIR, filename), 'w') as f:
        json.dump(payload, f)


# ---------------------------------------------------------------------------
# Tasks (2) and (3) — aggregate raw JSON files into a single CSV
# ---------------------------------------------------------------------------
def transform_data_into_csv(n_files=None, filename='data.csv'):
    parent_folder = RAW_FILES_DIR
    files = sorted(os.listdir(parent_folder), reverse=True)
    if n_files:
        files = files[:n_files]

    dfs = []
    for f in files:
        with open(os.path.join(parent_folder, f), 'r') as file:
            data_temp = json.load(file)
        for data_city in data_temp:
            dfs.append({
                'temperature': data_city['main']['temp'],
                'city': data_city['name'],
                'pression': data_city['main']['pressure'],
                'date': f.split('.')[0],
            })

    df = pd.DataFrame(dfs)
    print('\n', df.head(10))
    os.makedirs(CLEAN_DATA_DIR, exist_ok=True)
    df.to_csv(os.path.join(CLEAN_DATA_DIR, filename), index=False)


# ---------------------------------------------------------------------------
# Tasks (4*) — feature engineering, cross-validation, score push via XCom
# ---------------------------------------------------------------------------
def prepare_data(path_to_data=os.path.join(CLEAN_DATA_DIR, 'fulldata.csv')):
    df = pd.read_csv(path_to_data)
    df = df.sort_values(['city', 'date'], ascending=True)

    dfs = []
    for c in df['city'].unique():
        df_temp = df[df['city'] == c].copy()
        df_temp.loc[:, 'target'] = df_temp['temperature'].shift(1)
        for i in range(1, 10):
            df_temp.loc[:, 'temp_m-{}'.format(i)] = df_temp['temperature'].shift(-i)
        df_temp = df_temp.dropna()
        dfs.append(df_temp)

    df_final = pd.concat(dfs, axis=0, ignore_index=False)
    df_final = df_final.drop(['date'], axis=1)
    df_final = pd.get_dummies(df_final)

    features = df_final.drop(['target'], axis=1)
    target = df_final['target']
    return features, target


def compute_model_score(model, X, y):
    cross_validation = cross_val_score(
        model, X, y, cv=3, scoring='neg_mean_squared_error'
    )
    return cross_validation.mean()


def train_and_save_model(model, X, y, path_to_model=MODEL_PATH):
    model.fit(X, y)
    print(str(model), 'saved at ', path_to_model)
    dump(model, path_to_model)


MODELS = {
    'LinearRegression': LinearRegression,
    'DecisionTreeRegressor': DecisionTreeRegressor,
    'RandomForestRegressor': RandomForestRegressor,
}


def score_model_task(model_name, task_instance):
    X, y = prepare_data()
    model = MODELS[model_name]()
    score = compute_model_score(model, X, y)
    task_instance.xcom_push(key='score', value=score)
    print(f'{model_name} → neg_MSE = {score}')


# ---------------------------------------------------------------------------
# Task (5) — pick the best of the three models and retrain it on all data
# ---------------------------------------------------------------------------
def select_and_train_best_model(task_instance):
    scores = {
        name: task_instance.xcom_pull(
            key='score', task_ids=f'train_models.score_{name}'
        )
        for name in MODELS
    }
    # neg_mean_squared_error → the higher (closer to 0), the better
    best_name = max(scores, key=scores.get)
    print('Scores:', scores)
    print('Best model:', best_name)

    X, y = prepare_data()
    train_and_save_model(MODELS[best_name](), X, y, MODEL_PATH)


# ---------------------------------------------------------------------------
# DAG definition
# ---------------------------------------------------------------------------
with DAG(
    dag_id='weather_dag',
    description='Fetch weather data, transform it and train a regressor',
    tags=['datascientest', 'exam'],
    schedule_interval='* * * * *',
    start_date=days_ago(0),
    catchup=False,
    default_args={
        'owner': 'airflow',
        'retries': 1,
    },
) as dag:

    task_1_fetch = PythonOperator(
        task_id='fetch_weather_data',
        python_callable=fetch_weather_data,
    )

    task_2_dashboard = PythonOperator(
        task_id='transform_data_for_dashboard',
        python_callable=transform_data_into_csv,
        op_kwargs={'n_files': 20, 'filename': 'data.csv'},
    )

    task_3_fulldata = PythonOperator(
        task_id='transform_full_data',
        python_callable=transform_data_into_csv,
        op_kwargs={'n_files': None, 'filename': 'fulldata.csv'},
    )

    with TaskGroup('train_models') as train_models:
        for model_name in MODELS:
            PythonOperator(
                task_id=f'score_{model_name}',
                python_callable=score_model_task,
                op_kwargs={'model_name': model_name},
            )

    task_5_select = PythonOperator(
        task_id='select_and_train_best_model',
        python_callable=select_and_train_best_model,
    )

    task_1_fetch >> [task_2_dashboard, task_3_fulldata]
    task_3_fulldata >> train_models >> task_5_select
