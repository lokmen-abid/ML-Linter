# Exemple fautif : chaque ligne marquée « attendu » doit produire ML008.
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.utils import resample

X_r, y_r = SMOTE(random_state=0).fit_resample(X, y)  # attendu: ML008
X_tr, X_te, y_tr, y_te = train_test_split(X_r, y_r, random_state=0)

up = resample(df[df.label == 1], replace=True, n_samples=500, random_state=0)  # attendu: ML008
df_bal = pd.concat([df[df.label == 0], up])
train, test = train_test_split(df_bal, random_state=0)

X_s, y_s = SMOTE(random_state=0).fit_resample(X2, y2)  # attendu: ML008
scores = cross_val_score(LogisticRegression(), X_s, y_s, cv=5)