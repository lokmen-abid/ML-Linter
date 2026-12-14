from __future__ import annotations
import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Set

from .diagnostic import Diagnostic
from .rules import REGLES, Regle
from .source import Source, charger
from .imports import TableImports

@dataclass
class Contexte:
    source: Source
    imports: TableImports

    @property
    def arbre(self) -> ast.Module:
        return self.source.arbre


@dataclass
class Options:
    select: Set[str] = field(default_factory=set)
    ignore: Set[str] = field(default_factory=set)
    show_low: bool = False




def regles_actives(options: Options) -> List[Regle]:
    return [
        r for r in REGLES
        if (r.code in options.select if options.select else r.par_defaut)
        and r.code not in options.ignore
    ]


def analyser_source(source: Source, options: Options) -> List[Diagnostic]:
    ctx = Contexte(source, TableImports(source.arbre))
    sortie: List[Diagnostic] = []
    for regle in regles_actives(options):
        for d in regle.verifier(ctx):
            if source.est_ignore(d.ligne, d.regle):
                continue
            if d.confiance == "basse" and not options.show_low:
                continue
            d.cellule, d.ligne = source.localiser(d.ligne)
            sortie.append(d)
    sortie.sort(key=lambda d: (d.cellule or 0, d.ligne, d.colonne, d.regle))
    return sortie


def analyser_fichier(chemin: Path, options: Options):
    source = charger(chemin)
    return analyser_source(source, options), source.erreurs


def lister_fichiers(chemins: Iterable[str]) -> List[Path]:
    fichiers: List[Path] = []
    for c in chemins:
        p = Path(c)
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.suffix in (".py", ".ipynb") and not any(
                    part.startswith(".") or part in ("venv", "__pycache__") for part in f.parts
                ):
                    fichiers.append(f)
        elif p.suffix in (".py", ".ipynb"):
            fichiers.append(p)
    return fichiers