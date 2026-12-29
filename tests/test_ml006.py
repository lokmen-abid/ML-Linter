import json
import re

import pytest

from ml_linter.moteur import Options, analyser_fichier

ML006 = Options(select={"ML006"})

ENTETE = (
    "import numpy as np, pandas as pd\n"
    "from sklearn.ensemble import RandomForestClassifier\n"
    "from sklearn.metrics import accuracy_score, classification_report\n"
    "from sklearn.model_selection import GridSearchCV, cross_val_score\n"
    "m = RandomForestClassifier()\n"
    "m.fit(X, y)\n"
)  # 6 lignes
SCORE = "print(m.score(X, y))\n"  # évaluation sur l'entraînement, ligne 7


def lignes_attendues(chemin):
    texte = chemin.read_text(encoding="utf-8").splitlines()
    return {i for i, l in enumerate(texte, start=1) if re.search(r"# attendu: ML006\b", l)}


def analyser_code(tmp_path, code, options=ML006):
    f = tmp_path / "t.py"
    f.write_text(code, encoding="utf-8")
    diags, erreurs = analyser_fichier(f, options)
    assert not erreurs
    return diags


def test_fautif(exemples):
    f = exemples / "ml006_fautif.py"
    diags, _ = analyser_fichier(f, ML006)
    assert {d.line for d in diags} == lignes_attendues(f)
    assert all((d.severity, d.confidence) == ("moyenne", "haute") for d in diags)


def test_corrige(exemples):
    diags, _ = analyser_fichier(exemples / "ml006_corrige.py", ML006)
    assert diags == []


def test_message(tmp_path):
    (d,) = analyser_code(tmp_path, ENTETE + "print(accuracy_score(y, m.predict(X)))\n")
    assert (d.line, d.rule) == (7, "ML006")
    assert d.message == ("m is evaluated with accuracy_score on X (line 7), "
                         "the data it was trained on (line 6).")


def test_message_francais(tmp_path):
    (d,) = analyser_code(tmp_path, ENTETE + SCORE, Options(select={"ML006"}, langue="fr"))
    assert d.message.startswith("m est évalué avec score() sur X (ligne 7)")


def test_spec_positif_seul_le_train_est_evalue(tmp_path):
    # modèle jamais défini, jeu reconnu par son nom : une séparation existe ailleurs
    (d,) = analyser_code(tmp_path, "model.fit(X_train, y_train)\nprint(model.score(X_train, y_train))\n")
    assert (d.line, d.confidence) == (2, "moyenne")


def test_spec_negatif_train_et_test(tmp_path):
    assert analyser_code(tmp_path, "model.fit(X_train, y_train)\n"
                                   "print(model.score(X_train, y_train), model.score(X_test, y_test))\n") == []


@pytest.mark.parametrize("code", [
    "p = m.predict(X)\nprint(classification_report(y, p))\n",
    "p = (m.predict_proba(X)[:, 1] > 0.3).astype(int)\nprint(accuracy_score(y, p))\n",
    "print(accuracy_score(y.values, m.predict(X.values)))\n",
    SCORE + "print(m.feature_importances_)\n",
    SCORE + "sub['target'] = m.predict(X_new)\nsub.to_csv('sub.csv')\n",
])
def test_signale(tmp_path, code):
    assert len(analyser_code(tmp_path, ENTETE + code)) == 1


@pytest.mark.parametrize("code", [
    # évalué ailleurs, avant ou après
    SCORE + "print(m.score(X_new, y_new))\n",
    SCORE + "p = m.predict(X_new)\nprint(accuracy_score(y_new, p))\n",
    SCORE + "p = m.predict(X_new)\nprint(np.mean(p == y_new))\n",
    SCORE + "df['p'] = m.predict(X_new)\nprint(accuracy_score(df.y, df.p))\n",
    SCORE + "def tester():\n    return m.score(X_new, y_new)\n",
    # validation croisée du même modèle, ou de la même classe
    SCORE + "cross_val_score(m, X, y)\n",
    SCORE + "cross_val_score(RandomForestClassifier(), X, y)\n",
    SCORE + "GridSearchCV(RandomForestClassifier(), g).fit(X, y)\n",
    # le modèle part ailleurs : on ne sait pas ce qui en est fait
    SCORE + "evaluer(m)\n",
    SCORE + "modeles = [m]\n",
    # données ou réponses différentes de celles de fit
    "X = charger()\n" + SCORE,
    "print(m.score(X[100:], y[100:]))\n",
    "print(accuracy_score(y_vrai, m.predict(X)))\n",
    # aucune évaluation
    "print(m.predict(X))\n",
])
def test_ignore(tmp_path, code):
    assert analyser_code(tmp_path, ENTETE + code) == []


@pytest.mark.parametrize("code", [
    "from sklearn.linear_model import LassoCV\nm = LassoCV().fit(X, y)\nm.score(X, y)\n",
    "from sklearn.ensemble import RandomForestClassifier\n"
    "m = RandomForestClassifier(oob_score=True)\nm.fit(X, y)\nm.score(X, y)\nprint(m.oob_score_)\n",
    "m.fit(X, y, validation_split=0.2)\nm.score(X, y)\n",
    "def entrainer(m, X, y):\n    m.fit(X, y)\n    return m.score(X, y)\n",
    "def entrainer(X, y):\n    m = SVC()\n    m.fit(X, y)\n    print(m.score(X, y))\n    return m\n",
    "for m in modeles:\n    m.fit(X, y)\n    print(m.score(X, y))\n",
])
def test_ignore_autres_modeles(tmp_path, code):
    assert analyser_code(tmp_path, code) == []


def test_dans_une_fonction(tmp_path):
    (d,) = analyser_code(tmp_path, "def f(X, y):\n    m = SVC()\n    m.fit(X, y)\n    return m.score(X, y)\n")
    assert d.line == 4


def test_nom_reutilise_pour_un_autre_modele(tmp_path):
    (d,) = analyser_code(tmp_path, ENTETE + SCORE
                         + "m = SVC()\nm.fit(X, y)\nprint(m.score(X_new, y_new))\n")
    assert d.line == 7


def test_une_seule_alerte_par_modele(tmp_path):
    (d,) = analyser_code(tmp_path, ENTETE + SCORE + "print(accuracy_score(y, m.predict(X)))\n")
    assert d.line == 7


def test_noqa(tmp_path):
    assert analyser_code(tmp_path, ENTETE + "m.score(X, y)  # noqa: ML006\n") == []


def test_notebook(tmp_path):
    f = tmp_path / "t.ipynb"
    f.write_text(json.dumps({"cells": [{"cell_type": "code", "source": c} for c in (ENTETE, SCORE)]}),
                 encoding="utf-8")
    (d,), _ = analyser_fichier(f, ML006)
    assert (d.cell, d.line) == (2, 1)
    assert "(cell 1, line 6)" in d.message
