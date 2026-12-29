# Exemple fautif : chaque ligne marquée « attendu » doit produire ML006.
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.tree import DecisionTreeClassifier

forest = RandomForestClassifier(random_state=0)
forest.fit(X, y)
print(accuracy_score(y, forest.predict(X)))  # attendu: ML006

reg = LinearRegression().fit(X, prix)
prix_pred = reg.predict(X)
erreur = mean_squared_error(prix, prix_pred)  # attendu: ML006

# Kaggle : le test n'a pas de réponse, le seul score affiché vient de l'entraînement
tree = DecisionTreeClassifier(random_state=0)
tree.fit(X, y)
print(tree.score(X, y))  # attendu: ML006
reponses = tree.predict(X_kaggle)
pd.DataFrame({"id": ids, "target": reponses}).to_csv("submission.csv", index=False)
