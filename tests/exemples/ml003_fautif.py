# Exemple fautif : chaque ligne marquée « attendu » doit produire ML003.
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score, cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X_sel = SelectKBest(k=20).fit_transform(X, y)
cross_val_score(LogisticRegression(), X_sel, y, cv=5)  # attendu: ML003

X_s = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns)
search = GridSearchCV(SVC(), {"C": [1, 10]})
search.fit(X_s, y)  # attendu: ML003

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
pca = PCA(n_components=5).fit(X_train)
Z_train = pca.transform(X_train)
scores = cross_validate(SVC(), Z_train, y_train)  # attendu: ML003

print(cross_val_score(SVC(), TfidfVectorizer().fit_transform(textes), y))  # attendu: ML003
