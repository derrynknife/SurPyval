import sys,traceback,warnings
what,rep,name=sys.argv[1],int(sys.argv[2]),sys.argv[3]
src=open('nf/fits.py').read(); sys.argv=['x','/dev/null',what,'0']; exec(src[:src.index("for rep in range(N)")])
warnings.simplefilter('ignore')
for q in range(rep+1): f={'cause':cause,'nested':nested}[what](q)
m=f(); print(m._p() if hasattr(m,'_p') else m.params)
try: print(m.param_cb(name,method='lr'))
except Exception: print('\n'.join(traceback.format_exc().splitlines()[-34:]))
