import re

from ml_linter.moteur import Options, analyser_fichier

ML009 = Options(select={"ML009"})

ENTETE = (
    "import numpy as np\n"
    "from sklearn.model_selection import train_test_split\n"
    "from sklearn.neighbors import KNeighborsClassifier\n"
    "X_tr, X_te, y_tr, y_te = train_test_split(X, y)\n"
)


def lignes_attendues(chemin):
    texte = chemin.read_text(encoding="utf-8").splitlines()
    return {i for i, l in enumerate(texte, start=1) if re.search(r"# attendu: ML009\b", l)}


def analyser_code(tmp_path, code, options=ML009):
    f = tmp_path / "t.py"
    f.write_text(code, encoding="utf-8")
    diags, erreurs = analyser_fichier(f, options)
    assert not erreurs
    return diags


def test_fautif(exemples):
    f = exemples / "ml009_fautif.py"
    diags, _ = analyser_fichier(f, ML009)
    assert {d.line for d in diags} == lignes_attendues(f)
    assert all((d.severity, d.confidence) == ("moyenne", "moyenne") for d in diags)


def test_corrige(exemples):
    diags, _ = analyser_fichier(exemples / "ml009_corrige.py", ML009)
    assert diags == []


def test_message_cite_parametre_et_donnees(tmp_path):
    (d,) = analyser_code(tmp_path, ENTETE +
        "scores = []\n"
        "for k in range(1, 30):\n"
        "    m = KNeighborsClassifier(n_neighbors=k).fit(X_tr, y_tr)\n"
        "    scores.append(m.score(X_te, y_te))\n"
        "best_k = np.argmax(scores) + 1\n")
    assert d.line == 8
    assert d.message == "The loop (line 6) chooses n_neighbors using the score on X_te (line 8)."


def test_meilleur_modele(exemples):
    diags, _ = analyser_fichier(exemples / "ml009_fautif.py", ML009)
    (d,) = [d for d in diags if d.line == 15]
    assert "best model" in d.message


def test_set_params(tmp_path):
    diags = analyser_code(tmp_path, ENTETE +
        "m = KNeighborsClassifier()\n"
        "res = {}\n"
        "for k in [1, 3, 5]:\n"
        "    m.set_params(n_neighbors=k)\n"
        "    res[k] = m.fit(X_tr, y_tr).score(X_te, y_te)\n"
        "best = max(res, key=res.get)\n")
    assert [d.line for d in diags] == [9]


def test_sans_choix_rien(tmp_path):
    assert analyser_code(tmp_path, ENTETE +
        "for k in range(1, 30):\n"
        "    print(KNeighborsClassifier(n_neighbors=k).fit(X_tr, y_tr).score(X_te, y_te))\n") == []


def test_repli_par_le_nom(tmp_path):
    diags = analyser_code(tmp_path,
        "best = 0\n"
        "for k in range(1, 30):\n"
        "    s = KNN(n_neighbors=k).fit(X_train, y_train).score(X_test, y_test)\n"
        "    if s > best:\n"
        "        best, best_k = s, k\n")
    assert [d.line for d in diags] == [3]


def test_message_francais(tmp_path):
    (d,) = analyser_code(tmp_path, ENTETE +
        "scores = [KNeighborsClassifier(n_neighbors=k).fit(X_tr, y_tr).score(X_te, y_te) for k in range(1, 9)]\n"
        "best = np.argmax(scores)\n", Options(select={"ML009"}, langue="fr"))
    assert d.message.startswith("La boucle (ligne 5) choisit n_neighbors")


def test_max_direct_sur_generateur(tmp_path):
    diags = analyser_code(tmp_path, ENTETE +
        "print(max(KNeighborsClassifier(n_neighbors=k).fit(X_tr, y_tr).score(X_te, y_te) for k in range(1, 31)))\n")
    assert [d.line for d in diags] == [5]

# Faux positifs vus sur les exemples officiels de scikit-learn (0.3.1)

def test_if_sans_rapport_avec_le_score(tmp_path):
    # plot_out_of_core_classification.py : if i % 3 == 0 pour afficher la progression
    assert analyser_code(tmp_path, ENTETE +
        "stats = {}\n"
        "for i, (name, m) in enumerate(models.items()):\n"
        "    m.fit(X_tr, y_tr)\n"
        "    stats[name] = m.score(X_te, y_te)\n"
        "    if i % 3 == 0:\n"
        "        print(name, stats[name])\n") == []


def test_gridsearch_par_modele_sans_choix(tmp_path):
    # plot_discretization_classification.py : GridSearchCV(estimator=est), puis if ds_cnt == 0
    assert analyser_code(tmp_path, ENTETE +
        "from sklearn.model_selection import GridSearchCV\n"
        "for name, (est, grid) in zip(names, classifiers):\n"
        "    clf = GridSearchCV(estimator=est, param_grid=grid).fit(X_tr, y_tr)\n"
        "    score = clf.score(X_te, y_te)\n"
        "    if ds_cnt == 0:\n"
        "        print(name, score)\n") == []


def test_gridsearch_par_modele_avec_choix(tmp_path):
    # choisir entre plusieurs GridSearchCV avec le score TEST reste un réglage sur TEST
    (d,) = analyser_code(tmp_path, ENTETE +
        "from sklearn.model_selection import GridSearchCV\n"
        "res = {}\n"
        "for name, est in models.items():\n"
        "    res[name] = GridSearchCV(estimator=est, param_grid={}).fit(X_tr, y_tr).score(X_te, y_te)\n"
        "best = max(res, key=res.get)\n")
    assert "best model" in d.message


def test_min_pour_un_axe_de_graphique(tmp_path):
    # plot_kernel_approximation.py : np.min(scores) ne sert qu'à régler l'axe
    assert analyser_code(tmp_path, ENTETE +
        "import matplotlib.pyplot as plt\n"
        "m = KNeighborsClassifier()\n"
        "scores = []\n"
        "for k in [1, 3, 5]:\n"
        "    m.set_params(n_neighbors=k)\n"
        "    scores.append(m.fit(X_tr, y_tr).score(X_te, y_te))\n"
        "plt.plot(scores)\n"
        "plt.gca().set_ylim(np.min(scores), 1)\n") == []


def test_choix_sur_une_autre_liste(tmp_path):
    # max() porte sur les temps, pas sur les scores TEST
    assert analyser_code(tmp_path, ENTETE +
        "import time\n"
        "scores, temps = [], []\n"
        "for k in range(1, 30):\n"
        "    t0 = time.time()\n"
        "    m = KNeighborsClassifier(n_neighbors=k).fit(X_tr, y_tr)\n"
        "    temps.append(time.time() - t0)\n"
        "    scores.append(m.score(X_te, y_te))\n"
        "print(max(temps))\n") == []


# Vrais réglages qui doivent toujours être signalés

def test_score_propage_dans_une_variable(tmp_path):
    diags = analyser_code(tmp_path, ENTETE +
        "best = 0\n"
        "for k in range(1, 30):\n"
        "    acc = KNeighborsClassifier(n_neighbors=k).fit(X_tr, y_tr).score(X_te, y_te)\n"
        "    pct = acc * 100\n"
        "    if pct > best:\n"
        "        best, best_k = pct, k\n")
    assert [d.line for d in diags] == [7]


def test_max_cumule_dans_le_corps(tmp_path):
    diags = analyser_code(tmp_path, ENTETE +
        "best = 0\n"
        "for k in range(1, 30):\n"
        "    s = KNeighborsClassifier(n_neighbors=k).fit(X_tr, y_tr).score(X_te, y_te)\n"
        "    best = max(best, s)\n")
    assert [d.line for d in diags] == [7]


def test_idxmax_sur_une_serie(tmp_path):
    diags = analyser_code(tmp_path, ENTETE +
        "import pandas as pd\n"
        "res = {}\n"
        "for k in range(1, 30):\n"
        "    res[k] = KNeighborsClassifier(n_neighbors=k).fit(X_tr, y_tr).score(X_te, y_te)\n"
        "best_k = pd.Series(res).idxmax()\n")
    assert [d.line for d in diags] == [8]


def test_deuxieme_score_dans_la_boucle(tmp_path):
    # le choix porte sur le second score TEST de la boucle
    diags = analyser_code(tmp_path, ENTETE +
        "from sklearn.metrics import f1_score\n"
        "f1s = []\n"
        "for k in range(1, 30):\n"
        "    m = KNeighborsClassifier(n_neighbors=k).fit(X_tr, y_tr)\n"
        "    print(m.score(X_te, y_te))\n"
        "    f1s.append(f1_score(y_te, m.predict(X_te)))\n"
        "best_k = int(np.argmax(f1s)) + 1\n")
    assert [d.line for d in diags] == [9]