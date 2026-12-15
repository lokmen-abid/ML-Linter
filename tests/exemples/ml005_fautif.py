# Exemple fautif : chaque ligne marquée « attendu » doit produire ML005.
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, RFE, f_classif
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("data.csv")
corr = df.corr()["target"].abs()  # attendu: ML005
df = df[corr[corr > 0.3].index]
X = df.drop(columns="target")
y = df["target"]

scores, p = f_classif(X, y)  # attendu: ML005
X = X[X.columns[scores > 5]]

X_k = SelectKBest(f_classif, k=10).fit_transform(X, y)  # attendu: ML005
rfe = RFE(LogisticRegression(), n_features_to_select=5)
rfe.fit(X_k, y)  # attendu: ML005
X_r = rfe.transform(X_k)

X_tr, X_te, y_tr, y_te = train_test_split(X_r, y, random_state=0)