# Exemple corrigé : aucune ligne ne doit produire ML006.
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

forest = RandomForestClassifier(random_state=0)
forest.fit(X_train, y_train)
print(forest.score(X_train, y_train))  # comparé au score de test : bonne pratique
print(accuracy_score(y_test, forest.predict(X_test)))

logreg = LogisticRegression()
print(cross_val_score(logreg, X, y).mean())
logreg.fit(X, y)
print(logreg.score(X, y))

groupes = KMeans(n_clusters=3, random_state=0)
groupes.fit(X)
print(groupes.score(X))  # non supervisé
