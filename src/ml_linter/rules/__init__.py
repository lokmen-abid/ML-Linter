from .base import Regle
from .ml004 import ML004
from .ml001 import ML001
from .ml005 import ML005

REGLES: list[Regle] = [ML004(), ML001(), ML005()]