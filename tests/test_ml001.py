import json
import re

from ml_linter.moteur import Options, analyser_fichier

ML001 = Options(select={"ML001"})


def lignes_attendues(chemin):
    texte = chemin.read_text(encoding="utf-8").splitlines()
    return {i for i, l in enumerate(texte, start=1) if re.search(r"# attendu: ML001\b", l)}


def analyser_code(tmp_path, code, options=ML001):
    f = tmp_path / "t.py"
    f.write_text(code, encoding="utf-8")
    diags, erreurs = analyser_fichier(f, options)
    assert not erreurs
    return diags


ENTETE = (
    "from sklearn.model_selection import train_test_split\n"
    "from sklearn.preprocessing import StandardScaler\n"
)


def test_fautif(exemples):
    f = exemples / "ml001_fautif.py"
    diags, _ = analyser_fichier(f, ML001)
    assert {d.line for d in diags} == lignes_attendues(f)


def test_corrige(exemples):
    diags, _ = analyser_fichier(exemples / "ml001_corrige.py", ML001)
    assert diags == []


def test_gravite_et_confiance(exemples):
    diags, _ = analyser_fichier(exemples / "ml001_fautif.py", ML001)
    gravites = {d.line: d.severity for d in diags}
    assert gravites[13] == "moyenne"
    assert gravites[18] == "haute"
    assert all(d.confidence == "haute" for d in diags)


def test_spec_positif_scaler(tmp_path):
    diags = analyser_code(tmp_path, ENTETE +
        "X_s = StandardScaler().fit_transform(X)\n"
        "X_tr, X_te, y_tr, y_te = train_test_split(X_s, y)\n")
    (d,) = diags
    assert (d.line, d.rule) == (3, "ML001")
    assert "line 3" in d.message and "line 4" in d.message


def test_spec_negatif_apres_separation(tmp_path):
    assert analyser_code(tmp_path, ENTETE +
        "X_tr, X_te, y_tr, y_te = train_test_split(X, y)\n"
        "sc = StandardScaler().fit(X_tr)\n"
        "X_te = sc.transform(X_te)\n") == []


def test_sans_separation_rien(tmp_path):
    assert analyser_code(tmp_path, ENTETE + "X_s = StandardScaler().fit_transform(X)\n") == []


def test_ajustement_dans_l_appel_de_separation(tmp_path):
    diags = analyser_code(tmp_path, ENTETE +
        "a, b = train_test_split(StandardScaler().fit_transform(X))\n")
    assert [d.line for d in diags] == [3]


def test_nom_brut_confiance_moyenne(tmp_path):
    diags = analyser_code(tmp_path,
        "X_s = StandardScaler().fit_transform(X)\n"
        "a, b = train_test_split(X_s)\n")
    assert [d.confidence for d in diags] == ["moyenne"]


def test_message_francais(tmp_path):
    (d,) = analyser_code(tmp_path, ENTETE +
        "X_s = StandardScaler().fit_transform(X)\n"
        "a, b = train_test_split(X_s)\n", Options(select={"ML001"}, langue="fr"))
    assert d.message.startswith("StandardScaler est ajusté sur X")


def test_notebook_cite_la_cellule(tmp_path):
    cellules = [ENTETE, "X_s = StandardScaler().fit_transform(X)", "a, b = train_test_split(X_s)"]
    nb = {"cells": [{"cell_type": "code", "metadata": {}, "source": c, "outputs": []} for c in cellules],
          "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    f = tmp_path / "nb.ipynb"
    f.write_text(json.dumps(nb), encoding="utf-8")
    (d,) = analyser_fichier(f, ML001)[0]
    assert (d.cell, d.line) == (2, 1)
    assert "cell 3, line 1" in d.message


def test_noqa(tmp_path):
    assert analyser_code(tmp_path, ENTETE +
        "X_s = StandardScaler().fit_transform(X)  # noqa: ML001\n"
        "a, b = train_test_split(X_s)\n") == []