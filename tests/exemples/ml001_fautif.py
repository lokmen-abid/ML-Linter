# Exemple fautif : chaque ligne marquée « attendu » doit produire ML001.
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, TargetEncoder
from sklearn.impute import SimpleImputer
from category_encoders import TargetEncoder as CETargetEncoder

df = pd.read_csv("data.csv")
df["age"] = df["age"].fillna(df["age"].mean())  # attendu: ML001
X = df.drop(columns="y")
y = df["y"]

X = SimpleImputer().fit_transform(X)  # attendu: ML001
sc = StandardScaler()
sc.fit(X)  # attendu: ML001
X_s = sc.transform(X)

enc = TargetEncoder(target_type="binary").fit(df[["zip"]], y)  # attendu: ML001
df["zip_te"] = enc.transform(df[["zip"]])
df["zip_ce"] = CETargetEncoder().fit_transform(df["zip"], y)  # attendu: ML001

X_tr, X_te, y_tr, y_te = train_test_split(X_s, y, random_state=0)
Z_tr, Z_te, _, _ = train_test_split(df[["zip_te", "zip_ce"]], y, random_state=0)