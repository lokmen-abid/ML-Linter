from pathlib import Path
from ml_linter.moteur import analyser_source, Options
from ml_linter.source import Source
import ast


def alertes(code: str):
    src = Source("t.py", ast.parse(code))
    return [d.rule for d in analyser_source(src, Options())]


def test_tts_sans_graine():
    assert alertes("from sklearn.model_selection import train_test_split\ntrain_test_split(X)") == ["ML004"]

def test_tts_avec_graine():
    assert alertes("from sklearn.model_selection import train_test_split\ntrain_test_split(X, random_state=0)") == []

def test_kfold_sans_shuffle():
    assert alertes("from sklearn.model_selection import KFold\nKFold(5)") == []

def test_kfold_shuffle():
    assert alertes("from sklearn.model_selection import KFold\nKFold(5, shuffle=True)") == ["ML004"]

def test_alias():
    assert alertes("from sklearn.model_selection import train_test_split as tts\ntts(X)") == ["ML004"]

def test_autre_bibliotheque():
    assert alertes("from monpaquet import train_test_split\ntrain_test_split(X)") == []

def test_langue_fr():
    src = Source("t.py", ast.parse("from sklearn.model_selection import train_test_split\ntrain_test_split(X)"))
    d = analyser_source(src, Options(langue="fr"))[0]
    assert "sans random_state" in d.message

def test_langue_en_par_defaut():
    src = Source("t.py", ast.parse("from sklearn.model_selection import train_test_split\ntrain_test_split(X)"))
    d = analyser_source(src, Options())[0]
    assert "without random_state" in d.message