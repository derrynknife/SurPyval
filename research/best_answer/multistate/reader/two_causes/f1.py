import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
m = sp.ParametricCompetingRisks.fit(
    [[0, 1], [0, 1], [2, 2], [2, 2]], ["a", "b", None, None],
    c=[2, 2, 1, 1], dist=sp.Weibull,
)
(alpha, beta), other = m.models["a"].params, m.models["b"].params
H = lambda t: (t / alpha) ** beta  # the same law for both causes
right = -2 * np.log((1 - np.exp(-2 * H(1))) / 2) + 4 * H(2)
print(sp.__file__.split("/")[-3],getattr(m,"maximum",None), m.neg_ll(), right, alpha,beta, other)
print("cif at 1",[float(np.ravel(m.cif(1.,k))[0]) for k in "ab"],"right",(1-np.exp(-2*H(1)))/2,"lost",1-np.exp(-H(5e-324)))
M=sp.ParametricCompetingRisks.fit([[0,1],[1,2],[1,2],[2,3]],["a","a","b","b"],c=[2]*4,dist=sp.LogLogistic); print(getattr(M,"maximum",None),repr(M.neg_ll()),[v.params for v in M.models.values()],-4*np.log(1/4))
