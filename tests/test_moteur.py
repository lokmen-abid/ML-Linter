def test_dossier_parent_relatif(tmp_path, monkeypatch):
    # « ml-linter ../projet » : le « .. » ne doit pas exclure tous les fichiers
    from ml_linter.moteur import lister_fichiers
    projet = tmp_path / "projet"
    (projet / ".venv").mkdir(parents=True)
    (projet / "a.py").write_text("x = 1\n", encoding="utf-8")
    (projet / ".venv" / "b.py").write_text("x = 1\n", encoding="utf-8")
    ailleurs = tmp_path / "ailleurs"
    ailleurs.mkdir()
    monkeypatch.chdir(ailleurs)
    assert [f.name for f in lister_fichiers(["../projet"])] == ["a.py"]