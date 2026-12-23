import json
import re

import pytest

from ml_linter.moteur import Options, analyser_fichier

ML002 = Options(select={"ML002"})

ENTETE = (
    "from sklearn.model_selection import train_test_split\n"
    "from sklearn.preprocessing import StandardScaler\n"
    "X_tr, X_te, y_tr, y_te = train_test_split(X, y)\n"
)


def lignes_attendues(chemin):
    texte = chemin.read_text(encoding="utf-8").splitlines()
    return {i for i, l in enumerate(texte, start=1) if re.search(r"# attendu: ML002\b", l)}


def analyser_code(tmp_path, code, options=ML002):
    f = tmp_path / "t.py"
    f.write_text(code, encoding="utf-8")
    diags, erreurs = analyser_fichier(f, options)
    assert not erreurs
    return diags


def test_fautif(exemples):
    f = exemples / "ml002_fautif.py"
    diags, _ = analyser_fichier(f, ML002)
    assert {d.line for d in diags} == lignes_attendues(f)
    assert all((d.severity, d.confidence) == ("haute", "haute") for d in diags)


def test_corrige(exemples):
    diags, _ = analyser_fichier(exemples / "ml002_corrige.py", ML002)
    assert diags == []


def test_spec_positif_fit_transform(tmp_path):
    (d,) = analyser_code(tmp_path, ENTETE +
        "sc = StandardScaler()\n"
        "X_tr = sc.fit_transform(X_tr)\n"
        "X_te = sc.fit_transform(X_te)\n")
    assert (d.line, d.rule) == (6, "ML002")
    assert d.message == ("sc is fitted on X_te with fit_transform() (line 6), "
                         "which comes from train_test_split (line 3).")
    assert "transform(X_te)" in d.fix


def test_spec_positif_modele_par_le_nom(tmp_path):
    # aucune séparation dans le fichier : X_test est reconnu par son nom
    (d,) = analyser_code(tmp_path, "model.fit(X_test, y_test)\nprint(model.score(X_test, y_test))\n")
    assert (d.line, d.confidence) == (1, "moyenne")
    assert "looks like test data" in d.message


def test_spec_negatif_transform(tmp_path):
    assert analyser_code(tmp_path, ENTETE +
        "sc = StandardScaler().fit(X_tr)\n"
        "X_te = sc.transform(X_te)\n") == []


def test_la_lignee_l_emporte_sur_le_nom(tmp_path):
    assert analyser_code(tmp_path, "X_test = X_train.copy()\nmodel.fit(X_test, y)\n") == []


def test_separation_non_importee_confiance_moyenne(tmp_path):
    (d,) = analyser_code(tmp_path, "a, b = train_test_split(X)\nmodel.fit(b)\n")
    assert d.confidence == "moyenne"


@pytest.mark.parametrize("appel", [
    "model.fit(X_te[cols], y_te)",
    "model.fit(X_te[X_tr.columns], y_te)",  # les colonnes ne changent pas l'origine
    "model.fit(X_te.drop(columns='a'), y_te)",
    "model.fit(np.asarray(X_te), y_te)",
    "model.fit(sc.transform(X_te), y_te)",
    "model.fit(X=X_te, y=y_te)",
    "model.partial_fit(X_te, y_te)",
    "m = make_pipeline(StandardScaler(), SVC()).fit(X_te, y_te)",
    "models['rf'].fit(X_te, y_te)",
])
def test_formes_signalees(tmp_path, appel):
    entete = ENTETE + "import numpy as np\nsc = StandardScaler().fit(X_tr)\n"
    assert [d.line for d in analyser_code(tmp_path, entete + appel + "\n")] == [6]


@pytest.mark.parametrize("appel", [
    "model.fit(X, y)",  # ajustement final sur toutes les données
    "model.fit(np.vstack([X_tr, X_te]), y)",
    "model.fit(X_tr, y_tr, validation_data=(X_te, y_te))",
    "norm.fit(X_te)",  # scipy.stats : pas un estimateur
    "Z = Normalizer().fit_transform(X_te)",  # rien d'appris
])
def test_formes_ignorees(tmp_path, appel):
    entete = ENTETE + "import numpy as np\nfrom scipy.stats import norm\n"
    assert analyser_code(tmp_path, entete + appel + "\n") == []


def test_validation_en_une_seule_separation(tmp_path):
    # X_val sort en 2e position, comme un test, mais son nom dit le contraire
    assert analyser_code(tmp_path, ENTETE +
        "X_a, X_val, y_a, y_val = train_test_split(X2, y2)\n"
        "calibre.fit(X_val, y_val)\n") == []


def test_nom_train_en_deuxieme_sortie(tmp_path):
    # vu dans les tests de scikit-learn (test_stacking.py)
    assert analyser_code(tmp_path, ENTETE +
        "X_train1, X_train2 = train_test_split(X2)\n"
        "model.fit(X_train2)\n") == []


def test_message_francais(tmp_path):
    (d,) = analyser_code(tmp_path, ENTETE + "model.fit(X_te, y_te)\n",
                         Options(select={"ML002"}, langue="fr"))
    assert d.message.startswith("model est ajusté sur X_te avec fit() (ligne 4)")


def test_notebook_cite_la_cellule(tmp_path):
    cellules = [ENTETE, "model.fit(X_te, y_te)"]
    nb = {"cells": [{"cell_type": "code", "metadata": {}, "source": c, "outputs": []} for c in cellules],
          "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    f = tmp_path / "nb.ipynb"
    f.write_text(json.dumps(nb), encoding="utf-8")
    (d,) = analyser_fichier(f, ML002)[0]
    assert (d.cell, d.line) == (2, 1)
    assert "cell 1, line 3" in d.message


def test_noqa(tmp_path):
    assert analyser_code(tmp_path, ENTETE + "model.fit(X_te, y_te)  # noqa: ML002\n") == []