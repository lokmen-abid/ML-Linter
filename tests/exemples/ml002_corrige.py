# Exemple corrigé : aucune ligne ne doit produire ML002.
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, random_state=0)

scaler = StandardScaler().fit(X_tr)
X_test_s = scaler.transform(X_test)  # transform sur le test : correct

model = RandomForestClassifier(random_state=0).fit(scaler.transform(X_tr), y_tr)
print(model.score(X_test_s, y_test), model.predict_proba(X_test_s))

calibre = CalibratedClassifierCV(model)
calibre.fit(X_val, y_val)  # jeu de validation : correct

y_test_num = LabelEncoder().fit_transform(y_test)  # seulement une liste de catégories
points = TSNE(random_state=0).fit_transform(X_test)  # projection pour un graphique

final = RandomForestClassifier(random_state=0)
final.fit(pd.concat([X_train, X_test]), pd.concat([y_train, y_test]))  # ajustement final sur tout