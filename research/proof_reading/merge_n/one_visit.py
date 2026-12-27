"""Parametric panels of one or two visits, which run off: seeds 100..179,
fixed before any run."""
import sys; S=sys.argv[1]; k=int(sys.argv[2])
exec(open(S).read().split("\npart=int")[0].replace("__file__","S"))
for s in range(100,180):
    if s%4!=k: continue
    x,st,i=panel(s,False,1+s%2)
    show(f"V {s}",lambda:sp.multistate.ParametricPanelMultiState.fit(x,st,i,transitions=T0,dist=sp.Weibull))
