import sys,warnings; sys.path.insert(0,"../wt"); from back import data,L; warnings.simplefilter("ignore"); D=dict(L)
for s in (593,823,2000):
    k,_=data(s); m=D["WPH"].fit(**k); print(s,m.maximum,-m.neg_ll(),m.params)
