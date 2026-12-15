# Exemple corrigé : aucune ligne ne doit produire ML005.
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("data.csv")
sns.heatmap(df.corr())  # simple graphique
print(df.corrwith(df["target"]))  # simple affichage
X = df.drop(columns="target")
y = df["target"]

X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
sel = SelectKBest(f_classif, k=10).fit(X_tr, y_tr)
X_tr_k = sel.transform(X_tr)
X_te_k = sel.transform(X_te)

corr_tr = X_tr.corrwith(y_tr)  # corrélation sur l'entraînement : correct
cols = corr_tr[corr_tr.abs() > 0.3].index

pipe = make_pipeline(SelectKBest(f_classif, k=10), LogisticRegression())
pipe.fit(X_tr, y_tr)