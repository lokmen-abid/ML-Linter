# Exemple fautif : chaque ligne marquée « attendu » doit produire ML009.
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)

scores = []
for k in range(1, 30):
    m = KNeighborsClassifier(n_neighbors=k).fit(X_tr, y_tr)
    scores.append(m.score(X_te, y_te))  # attendu: ML009
best_k = np.argmax(scores) + 1

res = {n: accuracy_score(y_te, m.fit(X_tr, y_tr).predict(X_te)) for n, m in models.items()}  # attendu: ML009
best = max(res, key=res.get)

best_score = 0
for d in [2, 4, 8]:
    m = KNeighborsClassifier(leaf_size=d).fit(X_tr, y_tr)
    s = accuracy_score(y_te, m.predict(X_te))  # attendu: ML009
    if s > best_score:
        best_score, best_d = s, d