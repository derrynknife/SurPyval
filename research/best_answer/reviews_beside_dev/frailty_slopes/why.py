src=open('nf/fits.py').read(); import sys,warnings; sys.argv=['x','/dev/null','nested','0']; exec(src[:src.index("for rep in range(N)")]); warnings.simplefilter('ignore')
from surpyval._likelihood_ratio.search import _wald_sd
from surpyval._likelihood_ratio.search import central_gradient,lr_gradient_in
for q in range(6): f=nested(q)
m=f(); R=m._region(); c,l=R._lr_coords(); free=list(range(len(c))); print(R.params,l,[type(k).__name__ for k in c],[vars(k) for k in c]); print('sd',_wald_sd(R,c,free)); 
u=np.array([k.to_u(v) for k,v in zip(c,R.params)]); print('u',u)
fn=lambda u:R._lr_neg_ll(np.array([k.from_u(v) for k,v in zip(c,u)])); print('central',central_gradient(fn,u)); print('by hand',lr_gradient_in(R,np.asarray(R.params),free,c))
