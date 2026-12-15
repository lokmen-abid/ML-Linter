import re

from ml_linter.moteur import Options, analyser_fichier

ML005 = Options(select={"ML005"})

ENTETE = (
    "from sklearn.model_selection import train_test_split\n"
    "from sklearn.feature_selection import SelectKBest, f_classif\n"
)


def lignes_attendues(chemin):
    texte = chemin.read_text(encoding="utf-8").splitlines()
    return {i for i, l in enumerate(texte, start=1) if re.search(r"# attendu: ML005\b", l)}


def analyser_code(tmp_path, code, options=ML005):
    f = tmp_path / "t.py"
    f.write_text(code, encoding="utf-8")
    diags, erreurs = analyser_fichier(f, options)
    assert not erreurs
    return diags


def test_fautif(exemples):
    f = exemples / "ml005_fautif.py"
    diags, _ = analyser_fichier(f, ML005)
    assert {d.line for d in diags} == lignes_attendues(f)
    assert all(d.severity == "haute" for d in diags)


def test_corrige(exemples):
    diags, _ = analyser_fichier(exemples / "ml005_corrige.py", ML005)
    assert diags == []


def test_confiance_classe_haute_pandas_moyenne(exemples):
    diags, _ = analyser_fichier(exemples / "ml005_fautif.py", ML005)
    confiance = {d.line: d.confidence for d in diags}
    assert confiance[8] == "moyenne"
    assert confiance[13] == "moyenne"
    assert confiance[16] == "haute"


def test_spec_positif_selectkbest(tmp_path):
    (d,) = analyser_code(tmp_path, ENTETE +
        "X_k = SelectKBest(f_classif, k=10).fit_transform(X, y)\n"
        "X_tr, X_te, y_tr, y_te = train_test_split(X_k, y)\n")
    assert (d.line, d.rule) == (3, "ML005")
    assert d.message.startswith("SelectKBest selects features")


def test_spec_positif_pandas(tmp_path):
    (d,) = analyser_code(tmp_path, ENTETE +
        "corr = df.corr()['target'].abs()\n"
        "df = df[corr[corr > 0.3].index]\n"
        "train, test = train_test_split(df)\n")
    assert d.line == 3
    assert "df.corr()" in d.message


def test_spec_negatif_heatmap(tmp_path):
    assert analyser_code(tmp_path, ENTETE +
        "sns.heatmap(df.corr())\n"
        "train, test = train_test_split(df)\n") == []


def test_correlation_non_utilisee(tmp_path):
    assert analyser_code(tmp_path, ENTETE +
        "corr = df.corr()\n"
        "print(corr)\n"
        "train, test = train_test_split(df)\n") == []


def test_ml001_ne_signale_pas_la_selection(tmp_path):
    assert analyser_code(tmp_path, ENTETE +
        "X_k = SelectKBest(f_classif, k=10).fit_transform(X, y)\n"
        "a, b = train_test_split(X_k)\n", Options(select={"ML001"})) == []


def test_message_francais(tmp_path):
    (d,) = analyser_code(tmp_path, ENTETE +
        "X_k = SelectKBest(f_classif, k=10).fit_transform(X, y)\n"
        "a, b = train_test_split(X_k)\n", Options(select={"ML005"}, langue="fr"))
    assert d.message.startswith("SelectKBest choisit les variables")