"""Suivi des données (lignée) : spécification §0.3 et §0.4."""

from __future__ import annotations

import ast
import builtins
from dataclasses import dataclass, field
from typing import Dict, List, Optional

FULL, TRAIN, VAL, TEST = "FULL", "TRAIN", "VAL", "TEST"
NOM_SEPARATION = "sklearn.model_selection.train_test_split"

CATALOGUE: Dict[str, str] = {}
for _cat, _noms in {
    "T_STAT": "StandardScaler MinMaxScaler RobustScaler MaxAbsScaler QuantileTransformer "
    "PowerTransformer SimpleImputer KNNImputer IterativeImputer PCA TruncatedSVD KBinsDiscretizer",
    "T_SUP": "TargetEncoder LinearDiscriminantAnalysis",
    "T_SEL": "SelectKBest SelectPercentile SelectFpr SelectFdr SelectFwe GenericUnivariateSelect "
    "SelectFromModel RFE RFECV SequentialFeatureSelector",
    "T_TXT": "TfidfVectorizer CountVectorizer TfidfTransformer Tokenizer TextVectorization",
    "T_RES": "SMOTE ADASYN BorderlineSMOTE SVMSMOTE SMOTENC KMeansSMOTE RandomOverSampler "
    "RandomUnderSampler SMOTEENN SMOTETomek",
    "IGNORE": "FunctionTransformer Normalizer Binarizer PolynomialFeatures HashingVectorizer "
    "OneHotEncoder OrdinalEncoder LabelEncoder",
    "PIPELINE": "Pipeline make_pipeline",
}.items():
    for _nom in _noms.split():
        CATALOGUE[_nom] = _cat

BIBLIOTHEQUES = ("sklearn", "imblearn", "category_encoders", "keras", "tensorflow")
AJUSTEMENTS = {"fit", "fit_transform", "fit_resample", "partial_fit", "fit_on_texts", "adapt"}
TRANSFORMATIONS = {"transform", "fit_transform", "texts_to_sequences"}
STATISTIQUES = {"mean", "median", "mode", "std", "var", "min", "max", "quantile"}
CORRELATIONS = {"corr", "corrwith"}
FONCTIONS_SELECTION = {"f_classif", "f_regression", "chi2", "mutual_info_classif", "mutual_info_regression"}
# Validation croisée (ML008, ML003) : sklearn.model_selection
VALIDATIONS = {"cross_val_score", "cross_validate", "cross_val_predict", "learning_curve", "validation_curve"}
# Événements dont le résultat est suivi via l'affectation entière : corr = df.corr()["t"].abs()
SORTIES_PAR_AFFECTATION = CORRELATIONS | FONCTIONS_SELECTION | {"resample"}

@dataclass(eq=False)
class Version:
    nom: str
    ligne: int
    parents: List["Version"] = field(default_factory=list)
    etiquette: Optional[str] = None
    par_nom: bool = False  # étiquette devinée par le nom (X_test) : confiance moyenne

@dataclass(eq=False)
class Objet:
    """Un transformateur ou rééchantillonneur créé dans le code."""

    classe: str
    catalogue: str
    ligne: int
    resolu: bool
    dans_pipeline: bool = False

    @property
    def court(self) -> str:
        return self.classe.split(".")[-1]


@dataclass
class Ajustement:
    """t.fit(A), t.fit_transform(A)... : sur quoi l'objet a appris."""

    objet: Objet
    methode: str
    donnees: List[Version]
    ligne: int
    colonne: int
    sorties: List[Version] = field(default_factory=list)
    appel: Optional[ast.Call] = None

@dataclass
class Separation:
    ligne: int
    colonne: int
    entrees: List[Version]  # versions lues dans les arguments
    sorties: List[Version]
    resolu: bool  # False : train_test_split non importé (confiance abaissée)
    fonction: str = "train_test_split"  # ou cross_val_score... pour une validation


class Lignee:
    def __init__(self, arbre: ast.Module, imports) -> None:
        self.imports = imports
        self.courant: Dict[str, Version] = {}
        self.versions: List[Version] = []
        self.separations: List[Separation] = []
        self.validations = []
        self.lectures = {}
        self.objets: Dict[str, Objet] = {}
        self.ajustements: List[Ajustement] = []
        self.transformations: List[Ajustement] = []
        self._objets_anonymes: Dict[int, Objet] = {}
        self._parcourir(arbre.body)
        self._marquer_full()
        self._propager()

    def _parcourir(self, instructions):
        for instr in instructions:
            if isinstance(instr, ast.Assign):
                self._affecter(instr.targets, instr.value, instr.lineno)
            elif isinstance(instr, ast.AnnAssign) and instr.value is not None:
                self._affecter([instr.target], instr.value, instr.lineno)
            elif isinstance(instr, ast.AugAssign):
                self._affecter([instr.target], instr, instr.lineno)
            elif isinstance(instr, ast.Expr):  # sc.fit(X) sans affectation
                self._appels(instr.value)
                self._lire(instr.value)  # scores.append(m.score(X_te, y_te)) : lectures
            elif isinstance(instr, ast.For):
                self._affecter([instr.target], instr.iter, instr.lineno)
                self._parcourir(instr.body + instr.orelse)
            elif isinstance(instr, (ast.If, ast.While)):
                self._parcourir(instr.body + instr.orelse)
            elif isinstance(instr, ast.With):
                self._parcourir(instr.body)
            elif isinstance(instr, ast.Try):
                corps = instr.body + instr.orelse + instr.finalbody
                for h in instr.handlers:
                    corps += h.body
                self._parcourir(corps)
            elif isinstance(instr, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._fonction(instr)
            elif isinstance(instr, ast.ClassDef):
                self._parcourir(instr.body)
    def _fonction(self, fonction):
        """Le corps d'une fonction est analysé à part, avec ses propres variables."""
        courant, objets = self.courant, self.objets
        self.courant, self.objets = {}, {}
        self._parcourir(fonction.body)
        self.courant, self.objets = courant, objets

    def _lire(self, expr):
        fonctions = {id(n.func) for n in ast.walk(expr) if isinstance(n, ast.Call)}
        lues = []
        for n in ast.walk(expr):
            if not isinstance(n, ast.Name) or id(n) in fonctions:
                continue
            if n.id in self.objets:
                continue  # un estimateur n'est pas une donnée
            if n.id not in self.courant:
                if n.id in self.imports.noms or hasattr(builtins, n.id):
                    continue
                self._nouvelle(n.id, n.lineno, [])
            v = self.courant[n.id]
            self.lectures[id(n)] = v
            if v not in lues:
                lues.append(v)
        return lues

    def _nouvelle(self, nom, ligne, parents):
        v = Version(nom, ligne, parents)
        self.versions.append(v)
        self.courant[nom] = v
        return v

    def _affecter(self, cibles, valeur, ligne):
        evenements = self._appels(valeur)
        objet = self._objet_de(valeur)
        if objet is not None:
            for cible in cibles:
                if isinstance(cible, ast.Name):
                    self.objets[cible.id] = objet
                    self.courant.pop(cible.id, None)
            return
        for cible in cibles:
            if isinstance(cible, ast.Name):
                self.objets.pop(cible.id, None)
        avant = len(self.versions)
        if isinstance(valeur, ast.Call) and self._est_separation(valeur) is not None:
            self._separer(cibles, valeur, ligne)
            return
        parents = self._lire(valeur)
        for cible in cibles:
            self._lier(cible, parents, ligne)
        for ev in evenements:
            if ev.appel is valeur or ev.methode in SORTIES_PAR_AFFECTATION:
                ev.sorties = [v for v in self.versions[avant:] if v.ligne == ligne]

    def _lier(self, cible, parents, ligne):
        if isinstance(cible, ast.Name):
            self._nouvelle(cible.id, ligne, parents)
        elif isinstance(cible, (ast.Tuple, ast.List)):
            for elt in cible.elts:
                self._lier(elt, parents, ligne)
        elif isinstance(cible, ast.Starred):
            self._lier(cible.value, parents, ligne)
        elif isinstance(cible, (ast.Subscript, ast.Attribute)):
            base = cible
            while isinstance(base, (ast.Subscript, ast.Attribute)):
                base = base.value
            if isinstance(base, ast.Name):
                anciens = self._lire(cible)
                self._nouvelle(base.id, ligne, anciens + [p for p in parents if p not in anciens])

    # ---------- estimateurs ----------

    def _classe(self, appel):
        nom, resolu = self.imports.resoudre(appel.func)
        if nom is None:
            return None
        parties = nom.split(".")
        if resolu and parties[0] not in BIBLIOTHEQUES:
            return None
        if not resolu and len(parties) != 1:
            return None
        catalogue = CATALOGUE.get(parties[-1])
        return (nom, catalogue, resolu) if catalogue else None


    def _objet_de(self, expr):
        if isinstance(expr, ast.Name):
            return self.objets.get(expr.id)
        if not isinstance(expr, ast.Call):
            return None
        if isinstance(expr.func, ast.Attribute) and expr.func.attr in ("fit", "set_params"):
            return self._objet_de(expr.func.value)
        if id(expr) in self._objets_anonymes:
            return self._objets_anonymes[id(expr)]
        info = self._classe(expr)
        if info is None:
            return None
        objet = Objet(info[0], info[1], expr.lineno, info[2])
        self._objets_anonymes[id(expr)] = objet
        if objet.catalogue == "PIPELINE":
            for n in ast.walk(expr):
                if n is expr:
                    continue
                interne = self._objet_de(n) if isinstance(n, (ast.Name, ast.Call)) else None
                if interne is not None:
                    interne.dans_pipeline = True
        return objet

    def _appels(self, expr):
        """Enregistre les événements de expr (fit, transform, statistiques, sélection,
        rééchantillonnage, validation croisée), les appels les plus internes d'abord."""
        evenements = []
        statistiques = _statistiques_apprises(expr)
        for appel in _appels_internes_dabord(expr):
            ev = self._appel_de_fonction(appel)
            if ev is None:
                ev = self._appel_de_methode(appel, statistiques)
            if ev is None:
                continue
            if ev.methode not in TRANSFORMATIONS or ev.methode in AJUSTEMENTS:
                self.ajustements.append(ev)
            if ev.methode in TRANSFORMATIONS:
                self.transformations.append(ev)
            evenements.append(ev)
        return evenements

    def _appel_de_fonction(self, appel):
        """f_classif(X, y), resample(B, ...) -> Ajustement ; cross_val_score(m, X, y) -> validation."""
        nom, resolu = self.imports.resoudre(appel.func)
        if nom is None:
            return None
        parties = nom.split(".")
        if resolu and parties[0] != "sklearn":
            return None
        if not resolu and len(parties) != 1:
            return None
        court = parties[-1]
        if court in VALIDATIONS:
            arguments = list(appel.args[1:]) + [kw.value for kw in appel.keywords]
            entrees = [v for a in arguments for v in self._lire(a)]
            self.validations.append(Separation(appel.lineno, appel.col_offset + 1, entrees, [], resolu, court))
            return None
        if court in FONCTIONS_SELECTION:
            catalogue = "T_SEL"
        elif court == "resample":
            catalogue = "T_RES"
        else:
            return None
        donnees = self._lire(appel.args[0]) if appel.args else []
        objet = Objet(nom, catalogue, appel.lineno, resolu)
        return Ajustement(objet, court, donnees, appel.lineno, appel.col_offset + 1, appel=appel)

    def _appel_de_methode(self, appel, statistiques):
        """X.mean() (dans fillna / opération), df.corr(), sc.fit(...), sc.transform(...)."""
        if not isinstance(appel.func, ast.Attribute):
            return None
        methode = appel.func.attr
        base = appel.func.value
        if id(appel) in statistiques or (methode in CORRELATIONS and self._objet_de(base) is None):
            donnees = self._lire(base)  # df["age"].mean(), df.corr()
            if not donnees:
                return None
            catalogue = "T_SEL" if methode in CORRELATIONS else "T_STAT"
            objet = Objet("pandas." + methode, catalogue, appel.lineno, True)
        elif methode in AJUSTEMENTS | TRANSFORMATIONS:
            objet = self._objet_de(base)
            if objet is None:
                return None
            donnees = self._lire(appel.args[0]) if appel.args else []
        else:
            return None
        return Ajustement(objet, methode, donnees, appel.lineno, appel.col_offset + 1, appel=appel)

    def _est_separation(self, appel):
        nom, resolu = self.imports.resoudre(appel.func)
        if resolu and nom == NOM_SEPARATION:
            return True
        if not resolu and nom == "train_test_split":
            return False
        return None

    def _separer(self, cibles, appel, ligne):
        arguments = [self._lire(a) for a in appel.args]
        entrees = [v for liste in arguments for v in liste]
        sous_train = any(v.etiquette == TRAIN for v in entrees)
        sorties = []
        cible = cibles[0] if len(cibles) == 1 else None
        if isinstance(cible, (ast.Tuple, ast.List)) and all(isinstance(e, ast.Name) for e in cible.elts):
            for i, elt in enumerate(cible.elts):
                parents = arguments[i // 2] if i // 2 < len(arguments) else entrees
                v = self._nouvelle(elt.id, ligne, list(parents))
                v.etiquette = TRAIN if i % 2 == 0 else (VAL if sous_train else TEST)
                sorties.append(v)
        else:
            for c in cibles:
                self._lier(c, entrees, ligne)
        self.separations.append(
            Separation(ligne, appel.col_offset + 1, entrees, sorties, self._est_separation(appel))
        )

    def _marquer_full(self):
        a_voir = [v for s in self.separations for v in s.entrees]
        vues = set()
        while a_voir:
            v = a_voir.pop()
            if id(v) in vues:
                continue
            vues.add(id(v))
            if v.etiquette is None:
                v.etiquette = FULL
            a_voir.extend(v.parents)

    def _propager(self):
        """Hérite de l'étiquette des parents ; sans séparation visible, devine par le nom."""
        par_nom = not self.separations
        for v in self.versions:
            if v.etiquette is not None:
                continue
            parents = [p for p in v.parents if p.etiquette is not None]
            etiquettes = {p.etiquette for p in parents}
            if len(etiquettes) == 1:
                v.etiquette = etiquettes.pop()
                v.par_nom = any(p.par_nom for p in parents)
            elif len(etiquettes) > 1:
                v.etiquette = FULL
            elif par_nom:
                v.etiquette = _etiquette_par_nom(v.nom)
                v.par_nom = v.etiquette is not None
    def separation_suivante(self, ligne, suivies, validations=False):
        """Premier train_test_split (ou, si validations=True, première validation croisée)
        à partir de `ligne` qui reçoit une des versions `suivies` ou une version qui en dérive.
        None s'il n'y en a pas."""
        if not hasattr(self, "_ancetres_evenements"):
            self._ancetres_evenements = []
            for s in self.separations + self.validations:
                ids = set()
                for v in s.entrees:
                    ids.update(id(a) for a in self.ancetres(v))
                self._ancetres_evenements.append((s, ids))
            self._ancetres_evenements.sort(key=lambda c: c[0].ligne)
        for s, ids in self._ancetres_evenements:
            if s.fonction != "train_test_split" and not validations:
                continue
            if s.ligne >= ligne and any(id(v) in ids for v in suivies):
                return s
        return None

    def ancetres(self, v):
        resultat, a_voir, vues = [], [v], set()
        while a_voir:
            x = a_voir.pop()
            if id(x) in vues:
                continue
            vues.add(id(x))
            resultat.append(x)
            a_voir.extend(x.parents)
        return resultat


def _appels_internes_dabord(expr):
    """Les appels de expr dans l'ordre d'évaluation : A().fit(X).transform(X)."""
    resultat = []

    def visiter(n):
        for enfant in ast.iter_child_nodes(n):
            visiter(enfant)
        if isinstance(n, ast.Call):
            resultat.append(n)

    visiter(expr)
    return resultat

def _etiquette_par_nom(nom):
    """X_test, test_df, df_holdout -> TEST ; X_train, train -> TRAIN."""
    segments = nom.lower().split("_")
    if "test" in segments or "holdout" in segments:
        return TEST
    if "train" in segments:
        return TRAIN
    return None


def _est_statistique(n):
    return (
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr in STATISTIQUES
    )


def _lit_une_variable(n):
    return any(isinstance(x, ast.Name) for x in ast.walk(n))


def _statistiques_apprises(expr):
    """X.mean(), X.std()... utilisés pour transformer des données (fillna, (X - X.mean()) / X.std()).
    print(X.mean()) ou X.max() - 1 ne sont pas retenus."""
    retenus = set()
    for n in ast.walk(expr):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "fillna":
            for arg in list(n.args) + [kw.value for kw in n.keywords]:
                retenus.update(id(x) for x in ast.walk(arg) if _est_statistique(x))
        elif isinstance(n, ast.BinOp):
            for cote, autre in ((n.left, n.right), (n.right, n.left)):
                if _est_statistique(cote) and _lit_une_variable(autre):
                    retenus.add(id(cote))
    return retenus