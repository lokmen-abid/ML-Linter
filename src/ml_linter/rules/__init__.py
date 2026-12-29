from .base import Regle
from .ml004 import ML004
from .ml001 import ML001
from .ml005 import ML005
from .ml008 import ML008
from .ml009 import ML009
from .ml002 import ML002
from .ml007 import ML007
from .ml003 import ML003
from .ml006 import ML006

REGLES: list[Regle] = [ML004(), ML001(), ML005(), ML008(), ML009(), ML002(), ML007(), ML003(), ML006()]