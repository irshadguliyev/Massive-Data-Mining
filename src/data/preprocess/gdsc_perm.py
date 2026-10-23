import random

from .gdsc import GDSC

class GDSCperm(GDSC):
    def __init__(self):
        super().__init__()
        random.shuffle(self.cell_lines)
