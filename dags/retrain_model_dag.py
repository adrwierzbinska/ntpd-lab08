import datetime
import os
import shutil
import joblib
import pandas as pd
from airflow import DAG
from airflow.operators.python import PythonOperator
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

default_args = {
    "owner": "admin",
    "start_date": datetime.datetime(2023, 1, 1),
    "retries": 1,
}

def retrain_model(**kwargs):

    os.makedirs("models", exist_ok=True)

    df = pd.read_csv("data/new_data.csv")
    X = df.drop("target", axis=1)
    y = df["target"]

    # Trenowanie modelu
    clf = RandomForestClassifier(random_state=42)
    clf.fit(X, y)

    # Zapisywanie modelu z wersjonowaniem (timestamp)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = f"models/rf_model_{timestamp}.pkl"
    joblib.dump(clf, model_path)
    
    print(f"Nowy model wytrenowany i zapisany w: {model_path}")

    # Przekazanie ścieżki do nowego modelu do kolejnego zadania (XCom)
    kwargs['ti'].xcom_push(key='new_model_path', value=model_path)
    return model_path

def validate_and_promote(**kwargs):
    
    ti = kwargs['ti']
    # Pobranie ścieżki wytrenowanego modelu z XCom
    new_model_path = ti.xcom_pull(task_ids='retrain_model_task', key='new_model_path')
    
    if not new_model_path or not os.path.exists(new_model_path):
        raise FileNotFoundError("Nie znaleziono nowego modelu do walidacji.")

    # Wczytanie niezależnego zbioru walidacyjnego
    val_df = pd.read_csv("data/val_data.csv")
    X_val = val_df.drop("target", axis=1)
    y_val = val_df["target"]

    # Ocena nowego modelu
    new_model = joblib.load(new_model_path)
    new_preds = new_model.predict(X_val)
    new_accuracy = accuracy_score(y_val, new_preds)
    print(f"Accuracy nowego modelu: {new_accuracy:.4f}")

    # Konfiguracja ścieżki produkcyjnej
    prod_dir = "models/production"
    os.makedirs(prod_dir, exist_ok=True)
    prod_model_path = os.path.join(prod_dir, "production_model.pkl")

    promote = False

    # Porównanie z modelem produkcyjnym 
    if os.path.exists(prod_model_path):
        old_model = joblib.load(prod_model_path)
        old_preds = old_model.predict(X_val)
        old_accuracy = accuracy_score(y_val, old_preds)
        print(f"Accuracy starego modelu produkcyjnego: {old_accuracy:.4f}")

       
        if new_accuracy > old_accuracy:
            print("Nowy model osiągnął wyższy wynik, nastąpi wdrożenie na produkcję.")
            promote = True
        else:
            print("Stary model jest lepszy lub równy, nowy model pozostaje w archiwum.")
    else:
        print("Brak starego modelu na produkcji, wdrażanie nowego modelu jako pierwszego.")
        promote = True

    # Kopiowanie modelu do folderu produkcyjnego
    if promote:
        shutil.copy(new_model_path, prod_model_path)
        print(f"Sukces: Skopiowano {new_model_path} do {prod_model_path}")

# Definicja przepływu z harmonogramem co 1 dzień
with DAG(
    dag_id="retrain_model_dag",
    default_args=default_args,
    schedule_interval="@daily",  
    catchup=False,
    tags=["mlops", "retraining", "lab08"],
) as dag:

    task1 = PythonOperator(
        task_id="retrain_model_task",
        python_callable=retrain_model,
    )

    task2 = PythonOperator(
        task_id="validate_and_promote_task",
        python_callable=validate_and_promote,
    )

    task1 >> task2