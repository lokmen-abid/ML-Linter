from __future__ import annotations
from typing import TYPE_CHECKING, Iterator
from ..diagnostic import Diagnostic

if TYPE_CHECKING:
    from ..moteur import Contexte


class Regle:
    code: str = ""
    titre: str = ""
    par_defaut: bool = True   # False = seulement avec --select

    def verifier(self, ctx: "Contexte") -> Iterator[Diagnostic]:
        raise NotImplementedError