import itertools, collections, warnings, sys
import surpyval as sp
from surpyval.univariate.parametric._fit_inputs import too_few_distinct
from surpyval.univariate.parametric.fitters.spacings_proof import best_exists as be, spacings_of
from surpyval.univariate.parametric.fitters.squares_proof import best_exists as sq
from surpyval.univariate.parametric.fitters.mse import plotted_points
warnings.simplefilter('ignore')
C=collections.Counter(); ex={}
data=[]
for n in (1,2,3):
  for x in itertools.combinations_with_replacement([1.,2.,4.],n):
    for c in itertools.product([0,1,-1],repeat=n):
      d=sp.SurpyvalData(list(x),list(c))
      if (d.c==1).all() or (d.c==-1).all(): continue   # refused before the count
      data.append((x,c,d,plotted_points(d.x,d.c,d.n,d.t)))
print(len(data))
for D in (sp.Weibull,sp.Normal,sp.GumbelLEV,sp.BirnbaumSaunders,sp.Gamma,sp.Exponential,sp.Rayleigh):
  for x,c,d,(X,p) in data:
    r='refused' if too_few_distinct(d,D.k) is not None else 'fitted'
    for how in ('MPS','MSE'):
        k=be(D,spacings_of(d.x,d.c,d.n))[0] if how=='MPS' else sq(D,X,p)[0]
        C[how,D.name,r,k]+=1; ex.setdefault((how,D.name,r,k),[]).append((x,c,p.round(2).tolist()))
for k in sorted(C,key=str): print(k,C[k],ex[k][:3])
