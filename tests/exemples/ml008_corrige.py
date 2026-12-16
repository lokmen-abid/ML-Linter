# Exemple corrigé : aucune ligne ne doit produire ML008.
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression

X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
X_tr, y_tr = SMOTE(random_state=0).fit_resample(X_tr, y_tr)  # sur l'entraînement : correct

pipe = make_pipeline(SMOTE(random_state=0), LogisticRegression())
scores = cross_val_score(pipe, X, y, cv=5)  # SMOTE dans le pipeline : correct

X_r, y_r = SMOTE(random_state=0).fit_resample(X, y)  # résultat jamais séparé
print(len(X_r))