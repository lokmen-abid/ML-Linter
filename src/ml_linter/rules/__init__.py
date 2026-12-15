from .base import Regle
from .ml004 import ML004
from .ml001 import ML001

REGLES: list[Regle] = [ML004(), ML001()]