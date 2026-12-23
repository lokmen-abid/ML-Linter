"""ML002 – Ajustement sur les données de test (spécification §ML002).

o.fit(A), o.fit_transform(A), o.partial_fit(A) ou o.fit_resample(A), où A est une donnée TEST.
o peut être un transformateur, un modèle, un Pipeline ou une recherche d'hyperparamètres :
la règle part donc des appels eux-mêmes, pas du catalogue de classes.
"""

from __future__ import annotations

import ast

from ..diagnostic import Diagnostic
from ..i18n import t
from ..lignee import CATALOGUE, TEST
from .base import Regle

METHODES = {"fit", "fit_transform", "partial_fit", "fit_resample"}
# Rien d'appris (Normalizer) ou seulement une liste de catégories (spécification §0.5)
SANS_EFFET = {nom for nom, cat in CATALOGUE.items() if cat == "IGNORE"} | {
    "LabelBinarizer", "MultiLabelBinarizer"}
# Projections sans transform() : servent à dessiner les données, pas à évaluer un modèle
VISUALISATION = {"TSNE", "MDS", "SpectralEmbedding"}
# X_train, X_val = train_test_split(...) : la 2e sortie n'est pas toujours un jeu de test
PAS_UN_TEST = {"train", "val", "valid", "validation", "dev", "calib", "calibration"}


def _lieu(ctx, ligne):
    cellule, ligne_locale = ctx.source.localiser(ligne)
    if cellule is None:
        return t(ctx.langue, "ML001.ligne", ligne=ligne_locale)
    return t(ctx.langue, "ML001.cellule", cellule=cellule, ligne=ligne_locale)


def _nom_exclu(nom):
    """X_val, X_train2, y_calib : le nom dit que ce n'est pas un jeu de test."""
    return any(s.rstrip("0123456789") in PAS_UN_TEST for s in nom.lower().split("_"))


def _versions(expr, lectures):
    """Les données que désigne expr : X_te[cols] -> X_te, X_te.drop(...) -> X_te,
    np.array(X_te) -> X_te, pd.concat([X_tr, X_te]) -> X_tr et X_te."""
    if isinstance(expr, ast.Name):
        return [lectures[id(expr)]] if id(expr) in lectures else []
    if isinstance(expr, ast.Subscript):
        base = _versions(expr.value, lectures)
        if any(v.etiquette for v in base):
            return base
        return base + _versions(expr.slice, lectures)  # X[test_idx]
    if isinstance(expr, (ast.Attribute, ast.Starred)):
        return _versions(expr.value, lectures)
    if isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Attribute):
            base = _versions(expr.func.value, lectures)
            if base and expr.func.attr not in ("transform", "predict", "predict_proba"):
                return base
        return _versions(expr.args[0], lectures) if expr.args else []
    if isinstance(expr, (ast.List, ast.Tuple)):
        return [v for e in expr.elts for v in _versions(e, lectures)]
    if isinstance(expr, ast.BinOp):
        return _versions(expr.left, lectures) + _versions(expr.right, lectures)
    return []


def _donnee_ajustee(appel):
    """Le premier argument de fit, ou fit(X=...)."""
    if appel.args:
        return appel.args[0]
    return next((kw.value for kw in appel.keywords if kw.arg in ("X", "x")), None)


def _constructions(arbre):
    """nom -> [(ligne, appel)] pour chaque nom = Classe(...)."""
    trouvees = {}
    for n in ast.walk(arbre):
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call):
            for c in n.targets:
                if isinstance(c, ast.Name):
                    trouvees.setdefault(c.id, []).append((n.lineno, n.value))
    return trouvees


def _classe(ctx, expr, ligne, constructions):
    """Nom court de la classe de l'objet ajusté (StandardScaler), None si inconnue."""
    if isinstance(expr, ast.Name):
        avant = [c for c in constructions.get(expr.id, []) if c[0] <= ligne]
        if not avant:
            return None
        expr = max(avant, key=lambda c: c[0])[1]
    while (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)
            and expr.func.attr in ("fit", "set_params", "set_output")):
        expr = expr.func.value  # sc = StandardScaler().fit(X)
    if not isinstance(expr, ast.Call):
        return None
    nom, _ = ctx.imports.resoudre(expr.func)
    return nom.split(".")[-1] if nom else None


class ML002(Regle):
    code = "ML002"
    titre = "Ajustement sur les données de test"

    def verifier(self, ctx):
        lignee = ctx.lignee
        origine = {id(v): s for s in lignee.separations for v in s.sorties}
        constructions = _constructions(ctx.arbre)
        deja = set()
        for appel in ast.walk(ctx.arbre):
            if not (isinstance(appel, ast.Call) and isinstance(appel.func, ast.Attribute)
                    and appel.func.attr in METHODES) or appel.lineno in deja:
                continue
            argument = _donnee_ajustee(appel)
            if argument is None:
                continue
            versions = [v for v in _versions(argument, lignee.lectures) if v.etiquette]
            # un mélange (pd.concat([X_tr, X_te])) est un ajustement final sur tout : hors règle
            if not versions or any(v.etiquette != TEST for v in versions):
                continue
            donnee = versions[0]

            objet = appel.func.value
            if ctx.imports.resoudre(objet)[1]:
                continue  # scipy.stats.norm.fit(X_te) : une fonction de module, pas un estimateur
            classe = _classe(ctx, objet, appel.lineno, constructions)
            if classe in SANS_EFFET | VISUALISATION:
                continue

            # la sortie TEST de train_test_split dont vient la donnée
            source = next((a for a in lignee.ancetres(donnee)
                           if id(a) in origine and a.etiquette == TEST), None)
            if _nom_exclu(donnee.nom) or (source is not None and _nom_exclu(source.nom)):
                continue
            separation = origine[id(source)] if source is not None else None
            deja.add(appel.lineno)

            # scaler, StandardScaler (créé en ligne), sinon le code : models["rf"], clone(est)
            anonyme = classe and (classe[0].isupper() or classe == "make_pipeline")
            nom = objet.id if isinstance(objet, ast.Name) else classe if anonyme else ast.unparse(objet)
            infos = dict(objet=nom, donnees=donnee.nom, methode=appel.func.attr,
                         lieu=_lieu(ctx, appel.lineno))
            if separation is None:  # reconnu par son nom, sans séparation dans le fichier
                message = t(ctx.langue, "ML002.message_nom", **infos)
            else:
                message = t(ctx.langue, "ML002.message", separation=_lieu(ctx, separation.ligne), **infos)
            yield Diagnostic(
                file=ctx.source.chemin,
                line=appel.lineno,
                column=appel.col_offset + 1,
                rule=self.code,
                severity="haute",
                confidence="haute" if separation is not None and separation.resolu else "moyenne",
                message=message,
                why=t(ctx.langue, "ML002.why"),
                fix=t(ctx.langue, "ML002.fix_" + appel.func.attr, donnees=donnee.nom),
            )