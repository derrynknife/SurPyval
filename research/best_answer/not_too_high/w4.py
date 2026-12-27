import warnings; warnings.simplefilter("ignore")
import numpy as np, autograd, surpyval as sp
from surpyval.univariate.regression._likelihood import model_log_window as W
for D,p,a,b in((sp.Weibull,(1000.,.1),10.,20.),(sp.LogLogistic,(10.,1.5),8.,10.)):
  for l in(-700.,-707,-708,-708.5,-709,-712):
    v=lambda q:W(sp.PH(D),np.array([a]),np.array([b]),np.array([[1.]]),*q)[0]
    P=np.array([*p,l]); print(D.name,l,v(P)-l,autograd.grad(v)(P))
