# Exemple corrigé : aucune ligne ne doit produire ML007.
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

mots = CountVectorizer(stop_words="english")
print(mots.fit_transform(df["text"]).sum(axis=0))  # comptage des mots, sans modèle

H = HashingVectorizer().fit_transform(df["text"])  # sans état : rien d'appris
H_train, H_test = train_test_split(H, random_state=0)

X_train, X_test, y_train, y_test = train_test_split(df["text"], df["label"], random_state=0)
vec = TfidfVectorizer()
Z_train = vec.fit_transform(X_train)  # sur l'entraînement : correct
Z_test = vec.transform(X_test)

modele = make_pipeline(TfidfVectorizer(), LogisticRegression())
modele.fit(X_train, y_train)
print(modele.score(X_test, y_test))