import re

from ml_linter.moteur import Options, analyser_fichier

ML008 = Options(select={"ML008"})

ENTETE = (
    "from sklearn.model_selection import train_test_split\n"
    "from imblearn.over_sampling import SMOTE\n"
    "from sklearn.utils import resample\n"
)


def lignes_attendues(chemin):
    texte = chemin.read_text(encoding="utf-8").splitlines()
    return {i for i, l in enumerate(texte, start=1) if re.search(r"# attendu: ML008\b", l)}


def analyser_code(tmp_path, code, options=ML008):
    f = tmp_path / "t.py"
    f.write_text(code, encoding="utf-8")
    diags, erreurs = analyser_fichier(f, options)
    assert not erreurs
    return diags


def test_fautif(exemples):
    f = exemples / "ml008_fautif.py"
    diags, _ = analyser_fichier(f, ML008)
    assert {d.line for d in diags} == lignes_attendues(f)
    assert all(d.severity == "haute" for d in diags)


def test_corrige(exemples):
    diags, _ = analyser_fichier(exemples / "ml008_corrige.py", ML008)
    assert diags == []


def test_confiance(exemples):
    diags, _ = analyser_fichier(exemples / "ml008_fautif.py", ML008)
    confiance = {d.line: d.confidence for d in diags}
    assert confiance[8] == "haute"  # SMOTE
    assert confiance[11] == "moyenne"  # resample(..., replace=True)


def test_validation_croisee_citee(exemples):
    diags, _ = analyser_fichier(exemples / "ml008_fautif.py", ML008)
    (d,) = [d for d in diags if d.line == 15]
    assert "cross_val_score (line 16)" in d.message


def test_spec_positif_smote(tmp_path):
    (d,) = analyser_code(tmp_path, ENTETE +
        "X_r, y_r = SMOTE().fit_resample(X, y)\n"
        "X_tr, X_te, y_tr, y_te = train_test_split(X_r, y_r)\n")
    assert (d.line, d.rule) == (4, "ML008")
    assert d.message.startswith("SMOTE creates samples from the full data X")


def test_spec_negatif_sur_train(tmp_path):
    assert analyser_code(tmp_path, ENTETE +
        "X_tr, X_te, y_tr, y_te = train_test_split(X, y)\n"
        "X_tr, y_tr = SMOTE().fit_resample(X_tr, y_tr)\n") == []


def test_resample_sans_remise_ni_filtre_basse(tmp_path):
    code = ENTETE + "petit = resample(df, n_samples=1000)\na, b = train_test_split(petit)\n"
    assert analyser_code(tmp_path, code) == []  # confiance basse : masquée par défaut
    (d,) = analyser_code(tmp_path, code, Options(select={"ML008"}, show_low=True))
    assert d.confidence == "basse"


def test_message_francais(tmp_path):
    (d,) = analyser_code(tmp_path, ENTETE +
        "X_r, y_r = SMOTE().fit_resample(X, y)\n"
        "a, b, c, e = train_test_split(X_r, y_r)\n", Options(select={"ML008"}, langue="fr"))
    assert d.message.startswith("SMOTE crée des exemples")