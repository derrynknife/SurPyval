from types import SimpleNamespace as N; from surpyval.univariate.parametric.optimised_fit import OptimisedFitMixin as O
s=N(parameter_names=["alpha","beta","mu"])
for a,b,why in (([1,1,1e5],[1,1,1e-6],"mu to the other end"),([1,1,1e-2],[1,1,4e30],"seed 1195"),):
    f=dict(params=b); O._still_runs_off(s,dict(params=a,_runaway=["mu"]),f); print(why,f)
f=dict(params=[2.,1,1]); O._still_runs_off(s,dict(params=[.9,1,1],_runaway=["alpha"]),f); print("alpha fell to 0.9, the other is at 2.0",f)
f=dict(params=[2000.,1,1]); O._still_runs_off(s,dict(params=[5000.,1,1],_runaway=["alpha"]),f); print("the same way, down from 5000 to 2000",f)
