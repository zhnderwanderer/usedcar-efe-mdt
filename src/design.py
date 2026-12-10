import pandas as pd
from .preprocessing import Processor, NUM
from .feature_program import Program

class Design:
    def __init__(self,names=()):
        self.base = Processor()
        self.program = Program(names)

    def fit(self,x):
        self.base.fit(x)
        self.program.fit(x[NUM])
        return self

    def transform(self,x):
        return pd.concat([self.base.transform(x),self.program.transform(x[NUM])],axis=1)

