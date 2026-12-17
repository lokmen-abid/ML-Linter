from __future__ import annotations
import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Set
from functools import cached_property

from .diagnostic import Diagnostic
from .rules import REGLES, Regle
from .source import Source, charger
from .imports import TableImports
from .lignee import Lignee

@dataclass
class Contexte:
    source: Source
    imports: TableImports
    langue: str = "en"

    @property
    def arbre(self) -> ast.Module:
        return self.source.arbre
    @cached_property
    def lignee(self):
        """Suivi des données, construit une seule fois et partagé par les règles."""
        return Lignee(self.source.arbre, self.imports)


@dataclass
class Options:
    select: Set[str] = field(default_factory=set)
    ignore: Set[str] = field(default_factory=set)
    show_low: bool = False
    langue: str = "en"



def regles_actives(options: Options) -> List[Regle]:
    return [
        r for r in REGLES
        if (r.code in options.select if options.select else r.par_defaut)
        and r.code not in options.ignore
    ]


def analyser_source(source: Source, options: Options) -> List[Diagnostic]:
    ctx = Contexte(source, TableImports(source.arbre), options.langue)
    sortie: List[Diagnostic] = []
    for regle in regles_actives(options):
        for d in regle.verifier(ctx):
            if source.est_ignore(d.line, d.rule):
                continue
            if d.confidence == "basse" and not options.show_low:
                continue
            d.cell, d.line = source.localiser(d.line)
            sortie.append(d)
    sortie.sort(key=lambda d: (d.cell or 0, d.line, d.column, d.rule))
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
                # parties sous le dossier donné seulement : « ../projet » ne doit pas tout exclure
                if f.suffix in (".py", ".ipynb") and not any(
                        part.startswith(".") or part in ("venv", "__pycache__")
                        for part in f.relative_to(p).parts
                ):
                    fichiers.append(f)
        elif p.suffix in (".py", ".ipynb"):
            fichiers.append(p)
    return fichiers