import random

from .gdsc import GDSC

class GDSCperm(GDSC):
    def __init__(self, seed=42):
        super().__init__()
        random.Random(seed).shuffle(self.cell_lines)
