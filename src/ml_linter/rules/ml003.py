"""ML003 – Validation croisée sans Pipeline (spécification §ML003).

Une validation croisée (cross_val_score(m, Z, y), GridSearchCV(...).fit(Z, y)...) reçoit des
données Z déjà transformées par un objet ajusté sur ces mêmes données : à chaque pli, la partie
de validation a déjà servi à l'ajustement.
"""

from __future__ import annotations

import ast

from ..diagnostic import Diagnostic, abaisser
from ..i18n import t
from ..lignee import VALIDATIONS
from .base import Regle
from .ml001 import TARGET_ENCODER_SKLEARN
from .ml002 import _classe, _constructions, _donnee_ajustee, _lieu, _versions
from .ml007 import _rien_appris

RECHERCHES = {"GridSearchCV", "RandomizedSearchCV", "HalvingGridSearchCV", "HalvingRandomSearchCV"}
SUPERVISES = ("T_SUP", "T_SEL")  # lisent y : le score peut être fortement gonflé
CATALOGUES = SUPERVISES + ("T_STAT", "T_TXT")
# pca.fit_transform(X).shape, m.fit(sc.transform(X), y) : le résultat n'est plus la donnée transformée
ATTRIBUTS_SANS_DONNEES = {"shape", "size", "ndim", "columns", "index"}
METHODES_MODELE = {"fit", "score", "predict", "predict_proba", "decision_function"}


def _validations(ctx):
    """[(appel, nom affiché, expression des données, noms importés ?)]"""
    constructions = _constructions(ctx.arbre)
    trouvees = []
    for appel in ast.walk(ctx.arbre):
        if not isinstance(appel, ast.Call):
            continue
        nom, resolu = ctx.imports.resoudre(appel.func)
        court = nom.split(".")[-1] if nom else None
        if court in VALIDATIONS and (nom.startswith("sklearn.") if resolu else nom == court):
            donnees = appel.args[1] if len(appel.args) > 1 else next(
                (kw.value for kw in appel.keywords if kw.arg == "X"), None)
            trouvees.append((appel, court, donnees, resolu))
        elif isinstance(appel.func, ast.Attribute) and appel.func.attr == "fit":
            classe = _classe(ctx, appel.func.value, appel.lineno, constructions)
            if classe in RECHERCHES:
                importe = any(n.split(".")[-1] == classe or n == "sklearn" or n.startswith("sklearn.")
                              for n in ctx.imports.noms.values())
                trouvees.append((appel, classe + ".fit", _donnee_ajustee(appel), importe))
    return sorted((v for v in trouvees if v[2] is not None), key=lambda v: v[0].lineno)


def _garde_les_donnees(noeud, racine, parents):
    """La valeur de noeud arrive jusqu'à racine : pd.DataFrame(sc.fit_transform(X)) -> oui."""
    while noeud is not racine:
        noeud = parents[id(noeud)]
        if isinstance(noeud, ast.Attribute) and noeud.attr in ATTRIBUTS_SANS_DONNEES | METHODES_MODELE:
            return False
        if (isinstance(noeud, ast.Call) and isinstance(noeud.func, ast.Attribute)
                and noeud.func.attr in METHODES_MODELE):
            return False
    return True


def _sorties(ctx, tr, parents):
    """Les variables qui reçoivent le résultat de la transformation."""
    if tr.sorties:
        return tr.sorties
    instr = tr.appel
    while not isinstance(instr, ast.stmt):
        instr = parents[id(instr)]
    if not isinstance(instr, ast.Assign) or not _garde_les_donnees(tr.appel, instr.value, parents):
        return []
    noms = {n.id for c in instr.targets for n in ast.walk(c) if isinstance(n, ast.Name)}
    return [v for v in ctx.lignee.versions if v.ligne == instr.lineno and v.nom in noms]


def _ajustement(lignee, tr):
    """Le dernier ajustement de l'objet avant (ou pendant) la transformation."""
    if tr in lignee.ajustements:  # fit_transform
        return tr
    avant = [a for a in lignee.ajustements if a.objet is tr.objet and a.ligne <= tr.ligne]
    return avant[-1] if avant else None


def _memes_donnees(lignee, aj, tr):
    """L'objet a appris sur les lignes qu'il transforme. fit(X_train) puis transform(X_test) -> non."""
    if aj is tr:
        return True
    for a in aj.donnees:
        for b in tr.donnees:
            if any(x is a for x in lignee.ancetres(b)) or any(x is b for x in lignee.ancetres(a)):
                return True
    return False


class ML003(Regle):
    code = "ML003"
    titre = "Validation croisée sans Pipeline"

    def verifier(self, ctx):
        lignee = ctx.lignee
        validations = _validations(ctx)
        if not validations:
            return
        parents = {id(e): p for p in ast.walk(ctx.arbre) for e in ast.iter_child_nodes(p)}
        candidats = []  # (transformation, ajustement, sorties)
        for tr in lignee.transformations:
            objet = tr.objet
            if objet.catalogue not in CATALOGUES or objet.dans_pipeline:
                continue
            aj = _ajustement(lignee, tr)
            if aj is None or not _memes_donnees(lignee, aj, tr):
                continue
            # TargetEncoder de scikit-learn : fit_transform fait une validation croisée interne
            if objet.classe == TARGET_ENCODER_SKLEARN and aj.methode == "fit_transform":
                continue
            if objet.catalogue == "T_TXT" and _rien_appris(ctx, objet):
                continue
            candidats.append((tr, aj, _sorties(ctx, tr, parents)))

        groupes = {}  # une alerte par ajustement : le corriger règle toutes les validations qui suivent
        for appel, fonction, expr, resolu in validations:
            lues = _versions(expr, lignee.lectures)
            ancetres = {id(a) for v in lues for a in lignee.ancetres(v)}
            dedans = {id(n) for n in ast.walk(expr)}
            trouves = [
                (tr, aj) for tr, aj, sorties in candidats
                if any(id(v) in ancetres for v in sorties)
                or (id(tr.appel) in dedans and _garde_les_donnees(tr.appel, expr, parents))
            ]
            if not trouves:
                continue
            # plusieurs étapes (scaler puis SelectKBest) : citer la plus grave, puis la dernière
            _, aj = max(trouves, key=lambda c: (c[1].objet.catalogue in SUPERVISES, c[1].ligne))
            recu = ast.unparse(expr)
            if len(recu) > 40:
                recu = lues[0].nom if lues else "..."
            groupes.setdefault(id(aj), (aj, []))[1].append((appel, fonction, recu, resolu))

        for aj, touchees in groupes.values():
            appel, fonction, recu, resolu = touchees[0]
            objet = aj.objet
            supervise = objet.catalogue in SUPERVISES
            message = t(ctx.langue, "ML003.message", fonction=fonction, recu=recu, classe=objet.court,
                        donnees=aj.donnees[0].nom if aj.donnees else "?", lieu=_lieu(ctx, aj.ligne))
            autres = len({a.lineno for a, _, _, _ in touchees} - {appel.lineno})
            if autres:
                message += " " + t(ctx.langue, "ML003.autres", n=autres)
            yield Diagnostic(
                file=ctx.source.chemin,
                line=appel.lineno,
                column=appel.col_offset + 1,
                rule=self.code,
                severity="haute" if supervise else "moyenne",
                confidence="haute" if objet.resolu and resolu else abaisser("haute"),
                message=message,
                why=t(ctx.langue, "ML003.why_sup" if supervise else "ML003.why_stat"),
                fix=t(ctx.langue, "ML003.fix", classe=objet.court, fonction=fonction.split(".")[0]),
            )