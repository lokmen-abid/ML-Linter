from ml_linter.cli import main
from ml_linter.moteur import Options, analyser_fichier


def test_fichier_non_utf8_signale_sans_planter(tmp_path):
    f = tmp_path / "latin1.py"
    f.write_bytes('x = "café"\n'.encode("latin-1"))
    diags, erreurs = analyser_fichier(f, Options())
    assert diags == []
    assert erreurs and "illisible" in erreurs[0]


def test_un_fichier_illisible_n_arrete_pas_les_autres(tmp_path, capsys):
    (tmp_path / "a_latin1.py").write_bytes('x = "café"\n'.encode("latin-1"))
    (tmp_path / "b_fautif.py").write_text(
        "from sklearn.model_selection import train_test_split\n"
        "a, b = train_test_split(X)\n",
        encoding="utf-8",
    )
    code = main([str(tmp_path)])
    sortie = capsys.readouterr()
    assert code == 1
    assert "ML004" in sortie.out
    assert "illisible" in sortie.err