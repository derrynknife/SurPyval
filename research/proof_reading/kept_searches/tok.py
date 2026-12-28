import numpy as np
from surpyval.tests.conformance.kept import Kept, token
from surpyval.univariate.regression._likelihood_ratio import LikelihoodRegion as R
t=np.array([1.,2,4])
def make(edge=None):
    def nll(th): return float(np.sum(t/th[0]))
    r=R(nll,[2.],["a"],[(0,None)],set(),np.eye(1))
    if edge: r._lr_edge_scale=lambda *q: edge
    return r
h=Kept().held; print("another _lr_edge_scale, same token:",token(make(1e-9),h)==token(make(5.),h))
print("two marks, same token:",token(object(),h)==token(object(),h))
