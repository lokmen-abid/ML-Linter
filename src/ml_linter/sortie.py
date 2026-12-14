from __future__ import annotations
import json
from typing import List
from .diagnostic import Diagnostic
from .i18n import t


def position(d: Diagnostic) -> str:
    if d.cell is not None:
        return f"{d.file}:cell {d.cell}:{d.line}:{d.column}"
    return f"{d.file}:{d.line}:{d.column}"


def texte(diags: List[Diagnostic], langue: str = "en") -> str:
    blocs = [
        f"{position(d)} {d.rule} [{t(langue, 'sortie.gravite')}: {t(langue, d.severity)}, "
        f"{t(langue, 'sortie.confiance')}: {t(langue, d.confidence)}]\n"
        f"  {d.message}\n  {d.why}\n  {t(langue, 'sortie.correction')} {d.fix}"
        for d in diags
    ]
    blocs.append(t(langue, "sortie.total", n=len(diags)))
    return "\n\n".join(blocs)


def en_json(diags: List[Diagnostic]) -> str:
    return json.dumps([d.to_dict() for d in diags], ensure_ascii=False, indent=2)