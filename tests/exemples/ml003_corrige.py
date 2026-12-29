# Exemple corrigé : aucune ligne ne doit produire ML003.
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

cross_val_score(make_pipeline(SelectKBest(k=20), LogisticRegression()), X, y, cv=5)

search = GridSearchCV(make_pipeline(StandardScaler(), SVC()), {"svc__C": [1, 10]})
search.fit(X, y)

X_cat = OneHotEncoder().fit_transform(X)  # seulement une liste de catégories
cross_val_score(LogisticRegression(), X_cat, y)

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
scaler = StandardScaler().fit(X_train)
model = SVC().fit(scaler.transform(X_train), y_train)  # sans validation croisée : correct
print(model.score(scaler.transform(X_test), y_test))
