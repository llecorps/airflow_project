# weather_dag — notes de conception

## Architecture

```
fetch_weather_data
       ├── transform_data_for_dashboard   (20 derniers fichiers → data.csv)
       └── transform_full_data            (tous les fichiers → fulldata.csv)
              └── train_models [TaskGroup]
                     ├── score_LinearRegression
                     ├── score_DecisionTreeRegressor
                     └── score_RandomForestRegressor
                            └── select_and_train_best_model → best_model.pickle
```

## Choix

- **Airflow Variables** :
  - `cities` : liste JSON (`["paris","london","washington"]`)
  - `openweather_api_key` : clé OpenWeather
  Récupérées via `Variable.get(..., deserialize_json=True)` pour ne rien hard-coder.
- **Format de fichier brut** : `YYYY-MM-DD HH:MM.json` (UTC) — compatible avec `f.split('.')[0]` utilisé dans `transform_data_into_csv`.
- **TaskGroup `train_models`** : regroupe les 3 modèles parallèles (LinearRegression, DecisionTreeRegressor, RandomForestRegressor) conformément à la consigne.
- **XCom** : chaque tâche `score_*` push sa clé `score` ; `select_and_train_best_model` pull les 3 valeurs et prend le **max** (le scoring `neg_mean_squared_error` étant négatif, "meilleur" = plus proche de 0).
- **Schedule** : `* * * * *` avec `catchup=False`, conforme à la consigne "exécuté toutes les minutes".
- **Volumes** : les chemins `/app/raw_files` et `/app/clean_data` correspondent aux bind-mounts du `docker-compose.yaml` (dossiers `raw_files/` et `clean_data/` côté hôte, partagés avec le dashboard).

## Prérequis pour un run complet

`prepare_data` crée 9 lags + 1 target → besoin d'au moins ~15 observations par ville avant que les tâches d'entraînement ne réussissent. Laisser tourner uniquement `fetch_weather_data` une quinzaine de minutes au démarrage suffit.

## Lancement

```bash
# Variables Airflow (à faire une fois)
airflow variables set openweather_api_key "<YOUR_API_KEY>"
airflow variables set -j cities '["paris","london","washington"]'

# Dépauser le DAG
airflow dags unpause weather_dag
```
