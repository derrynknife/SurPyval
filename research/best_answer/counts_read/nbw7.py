import surpyval as sp,warnings
from gen import make,rows_to_data
warnings.simplefilter('ignore')
for s in (18,50,186,192,66,211,81,112):
    d=make('NB',s); m=sp.NegativeBinomial.fit(rows_to_data(sp,d),**d['opt']); print('  NB seed',s,m.maximum)
