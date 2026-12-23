import json
import re

import pytest

from ml_linter.moteur import Options, analyser_fichier

ML007 = Options(select={"ML007"})

ENTETE = (
    "from sklearn.model_selection import train_test_split\n"
    "from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer\n"
)


def lignes_attendues(chemin):
    texte = chemin.read_text(encoding="utf-8").splitlines()
    return {i for i, l in enumerate(texte, start=1) if re.search(r"# attendu: ML007\b", l)}


def analyser_code(tmp_path, code, options=ML007):
    f = tmp_path / "t.py"
    f.write_text(code, encoding="utf-8")
    diags, erreurs = analyser_fichier(f, options)
    assert not erreurs
    return diags


def test_fautif(exemples):
    f = exemples / "ml007_fautif.py"
    diags, _ = analyser_fichier(f, ML007)
    assert {d.line for d in diags} == lignes_attendues(f)
    assert all((d.severity, d.confidence) == ("moyenne", "haute") for d in diags)


def test_corrige(exemples):
    diags, _ = analyser_fichier(exemples / "ml007_corrige.py", ML007)
    assert diags == []


def test_spec_positif_tfidf(tmp_path):
    (d,) = analyser_code(tmp_path, ENTETE +
        'X = TfidfVectorizer().fit_transform(df["text"])\n'
        'X_tr, X_te, y_tr, y_te = train_test_split(X, df["label"])\n')
    assert (d.line, d.rule) == (3, "ML007")
    assert d.message == ("TfidfVectorizer is fitted on all the documents df with fit_transform() (line 3) "
                         "before train_test_split (line 4).")


def test_spec_positif_keras(tmp_path):
    (d,) = analyser_code(tmp_path,
        "from tensorflow.keras.preprocessing.text import Tokenizer\n" + ENTETE +
        "tok = Tokenizer(num_words=10000); tok.fit_on_texts(texts)\n"
        "x_tr, x_te = train_test_split(tok.texts_to_sequences(texts))\n")
    assert d.line == 4
    assert "fit_on_texts()" in d.fix


def test_spec_negatif_apres_separation(tmp_path):
    assert analyser_code(tmp_path, ENTETE +
        'X_tr, X_te, y_tr, y_te = train_test_split(df["text"], df["label"])\n'
        "vec = TfidfVectorizer(); X_tr = vec.fit_transform(X_tr); X_te = vec.transform(X_te)\n") == []


def test_sans_separation_rien(tmp_path):
    assert analyser_code(tmp_path, ENTETE + "X = TfidfVectorizer().fit_transform(docs)\n") == []


def test_ajustement_dans_l_appel_de_separation(tmp_path):
    diags = analyser_code(tmp_path, ENTETE +
        "a, b = train_test_split(TfidfVectorizer().fit_transform(docs))\n")
    assert [d.line for d in diags] == [3]


@pytest.mark.parametrize("construction, attendu", [
    ("CountVectorizer(vocabulary=mots)", 0),  # vocabulaire fourni : rien d'appris
    ("CountVectorizer(vocabulary=None)", 1),
    ("TfidfTransformer(use_idf=False)", 0),
    ("TfidfVectorizer(vocabulary=mots, use_idf=False)", 0),
    ("TfidfVectorizer(vocabulary=mots)", 1),  # les poids IDF sont encore appris
    ("TfidfVectorizer(use_idf=False)", 1),  # le vocabulaire est encore appris
])
def test_vocabulaire_et_idf(tmp_path, construction, attendu):
    diags = analyser_code(tmp_path, ENTETE +
        f"vec = {construction}\nX = vec.fit_transform(docs)\na, b = train_test_split(X)\n")
    assert len(diags) == attendu


def test_reajuste_apres_la_separation(tmp_path):
    # le premier fit sert à explorer, le second remplace ce qui a été appris
    assert analyser_code(tmp_path, ENTETE +
        "vec = CountVectorizer()\n"
        "vec.fit(docs)\n"
        "print(len(vec.vocabulary_))\n"
        "d_tr, d_te = train_test_split(docs)\n"
        "X_tr = vec.fit_transform(d_tr)\n"
        "X_te = vec.transform(d_te)\n") == []


def test_tokenizer_pre_entraine(tmp_path):
    # Hugging Face : rien n'est ajusté sur les documents
    assert analyser_code(tmp_path, "from transformers import AutoTokenizer\n" + ENTETE +
        "tok = AutoTokenizer.from_pretrained('bert-base-uncased')\n"
        "a, b = train_test_split(tok(docs))\n") == []


def test_nom_brut_confiance_moyenne(tmp_path):
    (d,) = analyser_code(tmp_path,
        "X = TfidfVectorizer().fit_transform(docs)\na, b = train_test_split(X)\n")
    assert d.confidence == "moyenne"


def test_pas_de_double_alerte_avec_ml001(tmp_path):
    diags = analyser_code(tmp_path, ENTETE +
        "X = TfidfVectorizer().fit_transform(docs)\n"
        "a, b = train_test_split(X, random_state=0)\n", Options())
    assert [d.rule for d in diags] == ["ML007"]


def test_message_francais(tmp_path):
    (d,) = analyser_code(tmp_path, ENTETE +
        "X = TfidfVectorizer().fit_transform(docs)\n"
        "a, b = train_test_split(X)\n", Options(select={"ML007"}, langue="fr"))
    assert d.message.startswith("TfidfVectorizer est ajusté sur tous les documents docs")


def test_notebook_cite_la_cellule(tmp_path):
    cellules = [ENTETE, "X = TfidfVectorizer().fit_transform(docs)", "a, b = train_test_split(X)"]
    nb = {"cells": [{"cell_type": "code", "metadata": {}, "source": c, "outputs": []} for c in cellules],
          "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    f = tmp_path / "nb.ipynb"
    f.write_text(json.dumps(nb), encoding="utf-8")
    (d,) = analyser_fichier(f, ML007)[0]
    assert (d.cell, d.line) == (2, 1)
    assert "cell 3, line 1" in d.message


def test_noqa(tmp_path):
    assert analyser_code(tmp_path, ENTETE +
        "X = TfidfVectorizer().fit_transform(docs)  # noqa: ML007\n"
        "a, b = train_test_split(X)\n") == []