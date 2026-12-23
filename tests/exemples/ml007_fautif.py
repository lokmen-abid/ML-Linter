# Exemple fautif : chaque ligne marquée « attendu » doit produire ML007.
from keras.layers import TextVectorization
from keras.preprocessing.text import Tokenizer
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.model_selection import train_test_split

X = TfidfVectorizer().fit_transform(df["text"])  # attendu: ML007
X_train, X_test, y_train, y_test = train_test_split(X, df["label"], random_state=0)

vec = CountVectorizer(min_df=2)
vec.fit(docs)  # attendu: ML007
docs_train, docs_test = train_test_split(docs, random_state=0)
Z_train, Z_test = vec.transform(docs_train), vec.transform(docs_test)

counts = CountVectorizer().fit_transform(corpus)  # attendu: ML007
tfidf = TfidfTransformer().fit_transform(counts)  # attendu: ML007
a, b = train_test_split(tfidf, random_state=0)

tok = Tokenizer(num_words=10000)
tok.fit_on_texts(texts)  # attendu: ML007
x_train, x_test = train_test_split(tok.texts_to_sequences(texts), random_state=0)

couche = TextVectorization(max_tokens=10000)
couche.adapt(avis)  # attendu: ML007
avis_train, avis_test = train_test_split(avis, random_state=0)