# Exemple corrigé : aucune ligne ne doit produire ML009.
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.neighbors import KNeighborsClassifier

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, random_state=0)

scores = []
for k in range(1, 30):  # réglage sur le jeu de validation : correct
    s = KNeighborsClassifier(n_neighbors=k).fit(X_tr, y_tr).score(X_val, y_val)
    scores.append(s)
best_k = np.argmax(scores) + 1

courbe = []
for k in range(1, 30):  # simple courbe, aucun choix
    courbe.append(KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train).score(X_test, y_test))
plt.plot(courbe)

for tr, te in KFold(5).split(X_train):  # plis de validation croisée
    m = KNeighborsClassifier(n_neighbors=5).fit(X_train[tr], y_train[tr])
    print(m.score(X_train[te], y_train[te]))

final = KNeighborsClassifier(n_neighbors=best_k).fit(X_train, y_train)
print(final.score(X_test, y_test))  # une seule évaluation finale