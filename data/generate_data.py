import pandas as pd
from sklearn.datasets import make_classification

# Generowanie syntetycznych danych 
X, y = make_classification(n_samples=1000, n_features=10, random_state=42)
df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(10)])
df["target"] = y

# Zapisanie paczki do trenowania i walidacji
df.iloc[:800].to_csv("data/new_data.csv", index=False)
df.iloc[800:].to_csv("data/val_data.csv", index=False)
print("Pliki new_data.csv oraz val_data.csv zostały wygenerowane")