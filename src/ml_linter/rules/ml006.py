"""ML006 – Modèle évalué sur ses données d'entraînement (spécification §ML006).

m.fit(A, yA), puis m.score(A, yA) ou metrique(yA, m.predict(A)), sans aucune autre évaluation
de m. La règle regarde donc toutes les utilisations de m : au moindre doute (score sur d'autres
données, validation croisée, m passé à une fonction ou renvoyé par return), elle se tait.
"""

from __future__ import annotations

import ast

from ..diagnostic import Diagnostic
from ..i18n import t
from ..lignee import CATALOGUE, VALIDATIONS
from .base import Regle
from .ml002 import _classe, _constructions, _lieu
from .ml009 import _est_metrique, _nom_appel

PREDICTIONS = {"predict", "predict_proba", "predict_log_proba", "decision_function"}
# score() n'y mesure pas une performance de prédiction
NON_SUPERVISES = {"KMeans", "MiniBatchKMeans", "BisectingKMeans", "GaussianMixture",
                  "BayesianGaussianMixture", "KernelDensity", "FactorAnalysis", "IsolationForest",
                  "OneClassSVM", "LocalOutlierFactor", "EllipticEnvelope"}
# fit(..., validation_data=...) (Keras), eval_set (XGBoost, LightGBM), oob_score=True (forêts)
OPTIONS_VALIDATION = {"validation_data", "validation_split", "eval_set", "oob_score"}
ATTRIBUTS_VALIDATION = {"oob_score_", "oob_prediction_", "oob_decision_function_",
                        "validation_scores_", "validation_score_"}
# fonctions qui reçoivent le modèle sans l'évaluer
SANS_EVALUER = {"print", "display", "type", "str", "repr", "dump", "dumps", "plot_tree",
                "export_text", "export_graphviz"}
# fonctions qui rangent ou affichent des prédictions sans les comparer (fichier Kaggle)
RANGEMENT = {"print", "display", "DataFrame", "Series", "concat", "to_csv", "savetxt", "astype", "array",
             "asarray", "ravel", "flatten", "reshape", "round", "int", "list", "dict", "head",
             "to_frame", "reset_index", "rename", "column_stack", "value_counts"}
# X.values, y.ravel(), np.array(y) : les mêmes données
MEMES_DONNEES = {"values", "ravel", "to_numpy", "copy", "flatten", "squeeze", "array", "asarray"}
PORTEES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


def _noeuds(portee):
    """Les nœuds d'une portée, sans entrer dans les fonctions qu'elle contient."""
    a_voir, resultat = list(ast.iter_child_nodes(portee)), []
    while a_voir:
        n = a_voir.pop()
        resultat.append(n)
        if not isinstance(n, PORTEES):
            a_voir.extend(ast.iter_child_nodes(n))
    return sorted((n for n in resultat if hasattr(n, "lineno")), key=lambda n: (n.lineno, n.col_offset))


def _base(expr):
    while isinstance(expr, (ast.Subscript, ast.Attribute)):
        expr = expr.value
    return expr.id if isinstance(expr, ast.Name) else None


def _simplifier(expr):
    """y_train.values.ravel() -> y_train ; np.array(y) -> y."""
    while True:
        appel = isinstance(expr, ast.Call)
        cible = expr.func if appel else expr
        if not (isinstance(cible, ast.Attribute) and cible.attr in MEMES_DONNEES):
            return expr
        expr = expr.args[0] if appel and expr.args else cible.value


def _argument(appel, position, noms):
    if len(appel.args) > position:
        return appel.args[position]
    return next((kw.value for kw in appel.keywords if kw.arg in noms), None)


class _Portee:
    """Un module ou le corps d'une fonction : affectations et utilisations, dans l'ordre."""

    def __init__(self, ctx, racine, parents, constructions):
        self.ctx, self.racine, self.parents = ctx, racine, parents
        self.constructions = constructions
        self.noeuds = _noeuds(racine)
        self.affectations = {}  # nom -> [(ligne, valeur ou None, nom = valeur ?)]
        for n in self.noeuds:
            cibles = []
            if isinstance(n, ast.Assign):
                cibles = [(c, n.value) for c in n.targets]
            elif isinstance(n, (ast.AnnAssign, ast.AugAssign)) and n.value is not None:
                cibles = [(n.target, n.value)]
            elif isinstance(n, (ast.For, ast.comprehension)):
                cibles = [(n.target, None)]
            elif isinstance(n, ast.withitem) and n.optional_vars is not None:
                cibles = [(n.optional_vars, None)]
            for cible, valeur in cibles:
                direct = isinstance(cible, ast.Name)
                elements = cible.elts if isinstance(cible, (ast.Tuple, ast.List)) else [cible]
                for e in elements:
                    nom = _base(e.value if isinstance(e, ast.Starred) else e)
                    if nom:
                        simple = direct and isinstance(n, ast.Assign)
                        self.affectations.setdefault(nom, []).append((n.lineno, valeur, simple))

    def memes_donnees(self, a, b, debut, fin):
        """a (ligne debut) et b (ligne fin) désignent les mêmes données, non modifiées entre les deux."""
        if a is None or b is None:
            return False
        a, b = _simplifier(a), _simplifier(b)
        if ast.dump(a) != ast.dump(b):
            return False
        noms = {n.id for n in ast.walk(a) if isinstance(n, ast.Name)}
        return not any(debut < ligne < fin for nom in noms for ligne, _, _ in self.affectations.get(nom, []))

    def predictions(self, expr, ligne, profondeur=3):
        """Les appels m.predict(...) d'où vient expr, à travers les variables (y_pred)."""
        trouves = set()
        for n in ast.walk(expr):
            if isinstance(n, ast.Call) and _nom_appel(n) in PREDICTIONS:
                trouves.add(id(n))
            elif isinstance(n, ast.Name) and profondeur:
                avant = [a for a in self.affectations.get(n.id, []) if a[0] < ligne]
                if avant and avant[-1][1] is not None:
                    trouves |= self.predictions(avant[-1][1], avant[-1][0], profondeur - 1)
        return trouves

    def seulement_rangees(self, appel):
        """m.predict(X_test) écrit dans un fichier ou affiché, jamais comparé à une réponse."""
        suivis, a_voir = set(), [appel]
        while a_voir:
            n = a_voir.pop()
            p = self.parents.get(id(n))
            while p is not None and not isinstance(p, ast.stmt):
                if isinstance(p, ast.Call) and _nom_appel(p) not in RANGEMENT:
                    return False
                if isinstance(p, ast.Compare) and not all(
                        isinstance(c, ast.Constant) for c in p.comparators):
                    return False
                if isinstance(p, (ast.BinOp, ast.Lambda, ast.comprehension)):
                    return False
                p = self.parents.get(id(p))
            if isinstance(p, ast.Assign):
                for c in p.targets:
                    nom = _base(c)
                    if nom is None:
                        return False
                    if nom not in suivis:
                        suivis.add(nom)
                        a_voir += [x for x in ast.walk(self.ctx.arbre) if isinstance(x, ast.Name)
                                   and x.id == nom and isinstance(x.ctx, ast.Load) and x.lineno > p.lineno]
            elif not isinstance(p, ast.Expr):
                return False
        return True

    def modeles(self):
        """[(nom, classe, ajustement initial, début, fin)] : model = SVC() puis model = LogisticRegression()
        sont deux modèles. Au niveau du module, un nom jamais défini (autre cellule) compte aussi."""
        trouves = []
        utilises = dict.fromkeys(
            n.func.value.id for n in self.noeuds
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "fit"
            and isinstance(n.func.value, ast.Name))
        for nom in list(utilises) + [n for n in self.affectations if n not in utilises]:
            affectations = self.affectations.get(nom, [])
            if not affectations:
                if isinstance(self.racine, ast.Module) and nom not in self.ctx.imports.noms:
                    trouves.append((nom, None, None, 0, float("inf")))
                continue
            if not all(simple and isinstance(valeur, ast.Call) for _, valeur, simple in affectations):
                continue  # variable de boucle, alias, m, h = ... : trop incertain
            debuts = [(ligne, valeur) for ligne, valeur, _ in affectations
                      if not (_nom_appel(valeur) == "fit" and _base(valeur.func.value) == nom)]
            for i, (ligne, valeur) in enumerate(debuts):
                fin = debuts[i + 1][0] if i + 1 < len(debuts) else float("inf")
                premier = valeur if _nom_appel(valeur) == "fit" else None
                classe = _classe(self.ctx, valeur, ligne, self.constructions)
                if any(kw.arg in OPTIONS_VALIDATION for n in ast.walk(valeur)
                       if isinstance(n, ast.Call) for kw in n.keywords):
                    continue
                trouves.append((nom, classe, premier, ligne, fin))
        return trouves

    def examiner(self, nom, premier, debut, fin):
        """(évalué ailleurs ou doute, [(fit, évaluation, nom affiché)] sur l'entraînement)."""
        ajustement, evaluations, predits = premier, [], {}
        if premier is not None and _argument(premier, 1, ("y",)) is None:
            return False, []  # non supervisé
        for n in self.noeuds:
            if not (isinstance(n, ast.Name) and n.id == nom and isinstance(n.ctx, ast.Load)):
                continue
            if not debut < n.lineno <= fin:
                continue
            p = self.parents[id(n)]
            if isinstance(p, ast.Expr):
                continue  # dernière ligne d'une cellule
            if not isinstance(p, ast.Attribute):
                if isinstance(p, ast.Call) and n in p.args and _nom_appel(p) in SANS_EVALUER:
                    continue
                return True, []  # passé à une fonction, renvoyé, rangé dans une liste...
            if p.attr in ATTRIBUTS_VALIDATION or p.attr == "partial_fit" or p.attr.startswith("staged_"):
                return True, []
            appel = self.parents[id(p)]
            if not (isinstance(appel, ast.Call) and appel.func is p):
                if p.attr in PREDICTIONS | {"score", "evaluate"}:
                    return True, []
                continue
            if p.attr == "fit":
                if (_argument(appel, 1, ("y",)) is None or not self._fit_simple(appel, nom)
                        or any(kw.arg in OPTIONS_VALIDATION or kw.arg is None for kw in appel.keywords)):
                    return True, []
                ajustement = appel
                continue
            if p.attr not in PREDICTIONS | {"score", "evaluate"}:
                continue
            if ajustement is None:
                return True, []
            lignes = ajustement.lineno, appel.lineno
            memes = self.memes_donnees(_argument(ajustement, 0, ("X", "x")),
                                       _argument(appel, 0, ("X", "x")), *lignes)
            if p.attr in PREDICTIONS:
                if memes:
                    predits[id(appel)] = ajustement
                elif not self.seulement_rangees(appel):
                    return True, []
            elif not memes or not self.memes_donnees(
                    _argument(ajustement, 1, ("y",)), _argument(appel, 1, ("y",)), *lignes):
                return True, []
            elif p.attr == "score":
                evaluations.append((ajustement, appel, "score()"))
        for n in self.noeuds:
            if not (predits and isinstance(n, ast.Call) and _est_metrique(self.ctx, n)):
                continue
            arguments = list(n.args) + [kw.value for kw in n.keywords]
            venues = [i for a in arguments for i in self.predictions(a, n.lineno) if i in predits]
            if not venues:
                continue
            ajustement = predits[venues[0]]
            y = _argument(ajustement, 1, ("y",))
            if not any(self.memes_donnees(y, a, ajustement.lineno, n.lineno) for a in arguments):
                return True, []  # comparé à une autre réponse que celle de fit
            evaluations.append((ajustement, n, _nom_appel(n)))
        return False, evaluations

    def _fit_simple(self, appel, nom):
        """m.fit(X, y) ou m = m.fit(X, y) ; autre = m.fit(X, y) donne un 2e nom au modèle."""
        p = self.parents.get(id(appel))
        if isinstance(p, ast.Expr):
            return True
        return isinstance(p, ast.Assign) and all(isinstance(c, ast.Name) and c.id == nom for c in p.targets)


def _classes_validees(ctx, constructions):
    """Classes passées à cross_val_score & co ou à une recherche ; None = classe inconnue."""
    classes = set()
    for n in ast.walk(ctx.arbre):
        if not isinstance(n, ast.Call):
            continue
        nom = _nom_appel(n) or ""
        if nom in VALIDATIONS or nom.endswith("SearchCV"):
            estimateur = _argument(n, 0, ("estimator",))
            classes.add(_classe(ctx, estimateur, n.lineno, constructions) if estimateur is not None else None)
    return classes


def _hors_sujet(classe):
    """Transformateurs, modèles non supervisés, LassoCV & co (validation croisée interne)."""
    if classe is None:
        return False
    return (classe in NON_SUPERVISES or classe.endswith("CV")
            or CATALOGUE.get(classe, "PIPELINE") != "PIPELINE" and classe != "LinearDiscriminantAnalysis")


class ML006(Regle):
    code = "ML006"
    titre = "Modèle évalué sur ses données d'entraînement"

    def verifier(self, ctx):
        arbre = ctx.arbre
        parents = {id(e): p for p in ast.walk(arbre) for e in ast.iter_child_nodes(p)}
        constructions = _constructions(arbre)
        validees = _classes_validees(ctx, constructions)
        racines = [arbre] + [n for n in ast.walk(arbre) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        portees = [_Portee(ctx, r, parents, constructions) for r in racines]

        examens, evalues = [], set()
        for portee in portees:
            ailleurs = self._noms_ailleurs(portee)
            for nom, classe, premier, debut, fin in portee.modeles():
                if _hors_sujet(classe):
                    continue
                doute, evaluations = portee.examiner(nom, premier, debut, fin)
                if doute or nom in ailleurs:
                    evalues.add((nom, classe))
                elif evaluations:
                    examens.append((nom, classe, evaluations))

        for nom, classe, evaluations in examens:
            if (nom, classe) in evalues or classe in validees or (validees and None in validees | {classe}):
                continue  # le même modèle est évalué correctement ailleurs
            ajustement, appel, fonction = min(evaluations, key=lambda e: e[1].lineno)
            donnees = _argument(ajustement, 0, ("X", "x"))
            separation = bool(ctx.lignee.separations) or any(
                v.par_nom for n in ast.walk(donnees) if id(n) in ctx.lignee.lectures
                for v in [ctx.lignee.lectures[id(n)]])
            texte = ast.unparse(donnees)
            yield Diagnostic(
                file=ctx.source.chemin,
                line=appel.lineno,
                column=appel.col_offset + 1,
                rule=self.code,
                severity="moyenne",
                confidence="moyenne" if separation else "haute",
                message=t(ctx.langue, "ML006.message", modele=nom, fonction=fonction,
                          donnees=texte if len(texte) <= 40 else _base(_simplifier(donnees)) or "X",
                          lieu=_lieu(ctx, appel.lineno), ajustement=_lieu(ctx, ajustement.lineno)),
                why=t(ctx.langue, "ML006.why"),
                fix=t(ctx.langue, "ML006.fix"),
            )

    def _noms_ailleurs(self, portee):
        """Noms lus dans une autre fonction que celle-ci sans y être définis : def evaluer(): model.score(...)"""
        ici = {id(n) for n in portee.noeuds}
        return {n.id for f in ast.walk(portee.racine) if isinstance(f, PORTEES) and f is not portee.racine
                for n in ast.walk(f) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and id(n) not in ici}