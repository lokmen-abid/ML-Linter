# Exemple corrigé : aucune ligne ne doit produire ML001.
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, TargetEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("data.csv")
df["b"] = df["b"].fillna(0)  # constante : rien d'appris
print(df.mean())  # simple affichage
X = df.drop(columns="y")
y = df["y"]

# TargetEncoder de scikit-learn : fit_transform fait une validation croisée interne
X_te_ok = TargetEncoder(target_type="binary").fit_transform(df[["zip"]], y)

X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
sc = StandardScaler().fit(X_tr)
X_tr_s = sc.transform(X_tr)
X_te_s = sc.transform(X_te)

pipe = make_pipeline(StandardScaler(), LogisticRegression())
pipe.fit(X_tr, y_tr)

# ajustement final sur tout, après l'évaluation : correct
final = StandardScaler().fit(X)