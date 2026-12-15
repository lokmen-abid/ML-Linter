import ast

from ml_linter.imports import TableImports
from ml_linter.lignee import FULL, TEST, TRAIN, VAL, Lignee

ENTETE = "from sklearn.model_selection import train_test_split\n"


def lignee(code, entete=ENTETE):
    arbre = ast.parse(entete + code)
    return Lignee(arbre, TableImports(arbre))


def etiquette(l, nom):
    return l.courant[nom].etiquette


def test_separation_simple():
    l = lignee("X_train, X_test, y_train, y_test = train_test_split(X, y)\n")
    assert etiquette(l, "X_train") == TRAIN
    assert etiquette(l, "y_train") == TRAIN
    assert etiquette(l, "X_test") == TEST
    assert etiquette(l, "y_test") == TEST
    assert len(l.separations) == 1


def test_entrees_et_ancetres_full():
    l = lignee(
        "df = charger()\n"
        "X = df.drop(columns='y')\n"
        "y = df['y']\n"
        "X_tr, X_te, y_tr, y_te = train_test_split(X, y)\n"
    )
    assert etiquette(l, "X") == FULL
    assert etiquette(l, "y") == FULL
    assert etiquette(l, "df") == FULL


def test_copies_heritent():
    l = lignee(
        "X_train, X_test = train_test_split(X)\n"
        "A = X_train.copy()\n"
        "B = X_test[cols]\n"
        "C = X_train.values\n"
        "X_train = X_train.dropna()\n"
    )
    assert etiquette(l, "A") == TRAIN
    assert etiquette(l, "B") == TEST
    assert etiquette(l, "C") == TRAIN
    assert etiquette(l, "X_train") == TRAIN


def test_concat_melange_full():
    l = lignee(
        "X_train, X_test = train_test_split(X)\n"
        "tout = pd.concat([X_train, X_test])\n"
    )
    assert etiquette(l, "tout") == FULL


def test_deuxieme_separation_val():
    l = lignee(
        "X_train, X_test = train_test_split(X)\n"
        "X_tr, X_val = train_test_split(X_train)\n"
    )
    assert etiquette(l, "X_tr") == TRAIN
    assert etiquette(l, "X_val") == VAL
    assert etiquette(l, "X_test") == TEST


def test_colonne_modifiee_puis_separation():
    l = lignee(
        "df['age'] = df['age'].fillna(0)\n"
        "train, test = train_test_split(df)\n"
    )
    premiere = l.versions[0]
    assert premiere.nom == "df" and premiere.etiquette == FULL
    assert etiquette(l, "train") == TRAIN


def test_branches_lues_lineairement():
    l = lignee(
        "if rapide:\n"
        "    X2 = X[:100]\n"
        "else:\n"
        "    X2 = X\n"
        "for i in range(3):\n"
        "    X2 = X2.copy()\n"
        "a, b = train_test_split(X2)\n"
    )
    assert etiquette(l, "X") == FULL
    assert etiquette(l, "a") == TRAIN


def test_sans_separation():
    l = lignee("X2 = X.copy()\n")
    assert etiquette(l, "X2") is None
    assert l.separations == []


def test_alias_module():
    l = lignee(
        "a, b = ms.train_test_split(X)\n",
        entete="import sklearn.model_selection as ms\n",
    )
    assert etiquette(l, "b") == TEST
    assert l.separations[0].resolu is True


def test_nom_brut_non_importe():
    l = lignee("a, b = train_test_split(X)\n", entete="")
    assert etiquette(l, "b") == TEST
    assert l.separations[0].resolu is False

# ---------- étape 2 : estimateurs ----------

ENTETE2 = (
    "from sklearn.model_selection import train_test_split\n"
    "from sklearn.preprocessing import StandardScaler, TargetEncoder\n"
    "from sklearn.pipeline import make_pipeline\n"
    "from sklearn.linear_model import LogisticRegression\n"
)


def test_fit_transform_sur_x():
    l = lignee("X_s = StandardScaler().fit_transform(X)\n", entete=ENTETE2)
    (aj,) = l.ajustements
    assert aj.objet.court == "StandardScaler"
    assert aj.objet.catalogue == "T_STAT"
    assert aj.methode == "fit_transform"
    assert [v.nom for v in aj.donnees] == ["X"]
    assert [v.nom for v in aj.sorties] == ["X_s"]


def test_fit_puis_transform():
    l = lignee(
        "sc = StandardScaler()\n"
        "X_tr, X_te = train_test_split(X)\n"
        "sc.fit(X_tr)\n"
        "X_te_s = sc.transform(X_te)\n",
        entete=ENTETE2,
    )
    (aj,) = l.ajustements
    assert aj.methode == "fit" and aj.donnees[0].etiquette == TRAIN
    (tr,) = l.transformations
    assert tr.objet is aj.objet
    assert etiquette(l, "X_te_s") == TEST


def test_objet_ajuste_en_ligne():
    l = lignee("sc = StandardScaler().fit(X)\nZ = sc.transform(X)\n", entete=ENTETE2)
    assert l.ajustements[0].objet is l.objets["sc"]
    assert l.transformations[0].objet is l.objets["sc"]


def test_x_reaffecte_par_fit_transform():
    l = lignee("X = StandardScaler().fit_transform(X)\n", entete=ENTETE2)
    aj = l.ajustements[0]
    assert aj.donnees[0] is not aj.sorties[0]
    assert aj.sorties[0].parents == [aj.donnees[0]]


def test_fit_dans_la_separation():
    l = lignee(
        "a, b = train_test_split(StandardScaler().fit_transform(X))\n", entete=ENTETE2
    )
    assert l.ajustements[0].donnees[0].etiquette == FULL


def test_pipeline_marque_les_etapes():
    l = lignee(
        "sc = StandardScaler()\n"
        "pipe = make_pipeline(sc, LogisticRegression())\n"
        "pipe.fit(X, y)\n",
        entete=ENTETE2,
    )
    assert l.objets["sc"].dans_pipeline
    assert l.objets["pipe"].catalogue == "PIPELINE"
    assert [a.objet.catalogue for a in l.ajustements] == ["PIPELINE"]


def test_modele_hors_catalogue_ignore():
    l = lignee("m = LogisticRegression().fit(X, y)\n", entete=ENTETE2)
    assert l.ajustements == []


def test_target_encoder_classe_complete():
    l = lignee("enc = TargetEncoder().fit(Xc, y)\n", entete=ENTETE2)
    assert l.objets["enc"].classe == "sklearn.preprocessing.TargetEncoder"
    assert l.objets["enc"].catalogue == "T_SUP"

# ---------- étape 3 : fonctions, notebooks, nom, pandas ----------

import json

from ml_linter.source import charger


def test_fonction_analysee_a_part():
    l = lignee(
        "def preparer(X):\n"
        "    X_tr, X_te = train_test_split(X)\n"
        "    return X_tr\n"
        "X_te = charger()\n"
    )
    assert etiquette(l, "X_te") is None
    assert len(l.separations) == 1


def test_repli_par_le_nom():
    l = lignee("X_test = pd.read_csv('t.csv')\ndf_train = pd.read_csv('a.csv')\n")
    assert etiquette(l, "X_test") == TEST and l.courant["X_test"].par_nom
    assert etiquette(l, "df_train") == TRAIN


def test_la_lignee_l_emporte_sur_le_nom():
    l = lignee("X_train = pd.read_csv('a.csv')\nX_test = X_train.copy()\n")
    assert etiquette(l, "X_test") == TRAIN


def test_pas_de_repli_si_separation_visible():
    l = lignee("a, b = train_test_split(X)\nX_test = pd.read_csv('t.csv')\n")
    assert etiquette(l, "X_test") is None


def test_statistiques_pandas():
    l = lignee(
        "df['age'] = df['age'].fillna(df['age'].mean())\n"
        "X = (X - X.mean()) / X.std()\n"
        "print(df.mean())\n"
        "z = df.max() - 1\n"
        "df['b'] = df['b'].fillna(0)\n"
    )
    assert [(a.methode, a.ligne) for a in l.ajustements] == [("mean", 2), ("mean", 3), ("std", 3)]
    assert l.ajustements[0].objet.classe == "pandas.mean"


def test_notebook_cellules_dans_l_ordre(tmp_path):
    cellules = [
        "from sklearn.model_selection import train_test_split",
        "X_s = X.copy()",
        "X_tr, X_te = train_test_split(X_s)",
    ]
    nb = {
        "cells": [{"cell_type": "code", "metadata": {}, "source": c, "outputs": []} for c in cellules],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    chemin = tmp_path / "nb.ipynb"
    chemin.write_text(json.dumps(nb), encoding="utf-8")
    source = charger(chemin)
    l = Lignee(source.arbre, TableImports(source.arbre))
    assert etiquette(l, "X") == FULL
    assert etiquette(l, "X_te") == TEST
    assert source.localiser(l.separations[0].ligne)[0] == 3