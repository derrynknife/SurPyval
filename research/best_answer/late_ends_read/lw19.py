import cProfile,pstats,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
m=sp.Gumbel.fit([2.,3,5,7,4,8.5],t=np.c_[np.full(6,-np.inf),np.full(6,1e6)]); p=cProfile.Profile(); p.enable(); m.maximum_check(); p.disable(); pstats.Stats(p).sort_stats("cumulative").print_stats(16)
