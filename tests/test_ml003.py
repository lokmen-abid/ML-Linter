import json
import re

import pytest

from ml_linter.moteur import Options, analyser_fichier

ML003 = Options(select={"ML003"})

ENTETE = (
    "import numpy as np, pandas as pd\n"
    "from sklearn.model_selection import GridSearchCV, cross_val_score, learning_curve, train_test_split\n"
    "from sklearn.preprocessing import StandardScaler, TargetEncoder\n"
    "from sklearn.feature_selection import SelectKBest\n"
    "from sklearn.pipeline import make_pipeline\n"
    "from sklearn.svm import SVC\n"
)  # 6 lignes


def lignes_attendues(chemin):
    texte = chemin.read_text(encoding="utf-8").splitlines()
    return {i for i, l in enumerate(texte, start=1) if re.search(r"# attendu: ML003\b", l)}


def analyser_code(tmp_path, code, options=ML003):
    f = tmp_path / "t.py"
    f.write_text(ENTETE + code, encoding="utf-8")
    diags, erreurs = analyser_fichier(f, options)
    assert not erreurs
    return diags


def test_fautif(exemples):
    f = exemples / "ml003_fautif.py"
    diags, _ = analyser_fichier(f, ML003)
    assert {d.line for d in diags} == lignes_attendues(f)
    assert [d.severity for d in diags] == ["haute", "moyenne", "moyenne", "moyenne"]
    assert all(d.confidence == "haute" for d in diags)


def test_corrige(exemples):
    diags, _ = analyser_fichier(exemples / "ml003_corrige.py", ML003)
    assert diags == []


def test_message(tmp_path):
    (d,) = analyser_code(tmp_path, "X_sel = SelectKBest(k=20).fit_transform(X, y)\n"
                                   "cross_val_score(SVC(), X_sel, y)\n")
    assert (d.line, d.rule) == (8, "ML003")
    assert d.message == ("cross_val_score receives X_sel, already transformed by SelectKBest "
                         "fitted on X (line 7).")
    assert "Pipeline" in d.fix


def test_message_francais(tmp_path):
    (d,) = analyser_code(tmp_path, "X = StandardScaler().fit_transform(X)\ncross_val_score(SVC(), X, y)\n",
                         Options(select={"ML003"}, langue="fr"))
    assert d.message.startswith("cross_val_score reçoit X, déjà transformé par StandardScaler")


@pytest.mark.parametrize("code", [
    "X[cols] = StandardScaler().fit_transform(X[cols])\ncross_val_score(SVC(), X, y)",
    "X_s = StandardScaler().fit(X).transform(X)\ncross_val_score(SVC(), X_s[cols], y)",
    "X_s = np.hstack([StandardScaler().fit_transform(X), Z])\nlearning_curve(SVC(), X_s, y)",
    "X_s = StandardScaler().fit_transform(X)\ncross_val_score(SVC(), X=X_s, y=y)",
    "X_s = StandardScaler().fit_transform(X)\ng = GridSearchCV(SVC(), p).fit(X_s, y)",
    "X_s = StandardScaler().fit_transform(X)\nfor m in modeles:\n    print(cross_val_score(m, X_s, y))",
    # ajusté sur toutes les données, puis validation croisée sur une partie
    "sc = StandardScaler().fit(X)\nA, B = train_test_split(X)\ncross_val_score(SVC(), sc.transform(A), y)",
])
def test_signale(tmp_path, code):
    assert len(analyser_code(tmp_path, code + "\n")) == 1


@pytest.mark.parametrize("code", [
    # objet ajusté sur d'autres lignes que celles de la validation croisée
    "A, B = train_test_split(X)\nsc = StandardScaler().fit(A)\ncross_val_score(SVC(), sc.transform(B), y)",
    "sc = StandardScaler().fit(X_externe)\ncross_val_score(SVC(), sc.transform(X), y)",
    # données transformées mais pas utilisées par la validation croisée
    "X_s = StandardScaler().fit_transform(X)\ncross_val_score(SVC(), X, y)",
    "y_s = StandardScaler().fit_transform(y)\ncross_val_score(SVC(), X, y_s)",
    "n = StandardScaler().fit_transform(X).shape[1]\ncross_val_score(SVC(), X[:, :n], y)",
    # l'étape est aussi dans le Pipeline validé
    "sc = StandardScaler()\nX_s = sc.fit_transform(X)\npipe = make_pipeline(sc, SVC())\ncross_val_score(pipe, X_s, y)",
    # validation croisée interne de TargetEncoder
    "X_e = TargetEncoder().fit_transform(X, y)\ncross_val_score(SVC(), X_e, y)",
    # fit d'un modèle simple
    "X_s = StandardScaler().fit_transform(X)\nSVC().fit(X_s, y)",
])
def test_ignore(tmp_path, code):
    assert analyser_code(tmp_path, code + "\n") == []


def test_l_etape_la_plus_grave_est_citee(tmp_path):
    (d,) = analyser_code(tmp_path, "X = SelectKBest().fit_transform(X, y)\n"
                                   "X = StandardScaler().fit_transform(X)\n"
                                   "cross_val_score(SVC(), X, y)\n")
    assert "SelectKBest" in d.message and d.severity == "haute"


def test_une_seule_alerte_par_ajustement(tmp_path):
    (d,) = analyser_code(tmp_path, "X_s = StandardScaler().fit_transform(X)\n"
                                   + "cross_val_score(SVC(), X_s, y)\n" * 3)
    assert d.line == 8
    assert "2 other validation(s)" in d.message


def test_smote_reste_a_ml008(tmp_path):
    code = ("from imblearn.over_sampling import SMOTE\n"
            "X_r, y_r = SMOTE(random_state=0).fit_resample(X, y)\n"
            "cross_val_score(SVC(), X_r, y_r)\n")
    diags = analyser_code(tmp_path, code, Options(select={"ML003", "ML008"}))
    assert [d.rule for d in diags] == ["ML008"]


def test_noqa(tmp_path):
    assert analyser_code(tmp_path, "X_s = StandardScaler().fit_transform(X)\n"
                                   "cross_val_score(SVC(), X_s, y)  # noqa: ML003\n") == []


def test_notebook(tmp_path):
    f = tmp_path / "t.ipynb"
    cellules = [ENTETE + "X_s = StandardScaler().fit_transform(X)", "cross_val_score(SVC(), X_s, y)"]
    f.write_text(json.dumps({"cells": [{"cell_type": "code", "source": c} for c in cellules]}),
                 encoding="utf-8")
    (d,), _ = analyser_fichier(f, ML003)
    assert (d.cell, d.line) == (2, 1)
    assert "(cell 1, line 7)" in d.message
