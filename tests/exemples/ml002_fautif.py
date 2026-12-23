# Exemple fautif : chaque ligne marquée « attendu » doit produire ML002.
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.fit_transform(X_test)  # attendu: ML002

model = RandomForestClassifier(random_state=0)
model.fit(X_test_s, y_test)  # attendu: ML002
print(model.score(X_test_s, y_test))

search = GridSearchCV(model, {"max_depth": [2, 4]})
search.fit(X_test[["a", "b"]], y_test)  # attendu: ML002

X_res, y_res = SMOTE(random_state=0).fit_resample(X_test, y_test)  # attendu: ML002