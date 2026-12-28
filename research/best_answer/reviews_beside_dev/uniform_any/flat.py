import sys; js=[int(v) for v in sys.argv[1:]]; sys.argv=['x']; exec(open('ua/run.py').read().split('if __name__')[0]); warnings.simplefilter('ignore')
from surpyval.univariate.parametric.fitters.direct_uniform import found_for
import json,glob; T={(d:=json.loads(s))['j']:d for f in glob.glob('ua/r.*.jl') for s in open(f)}
for j in js:
    kw,d=case(j); u=d['unit']; R=rows(**kw); R=tuple(v/u if k<4 else v for k,v in enumerate(R)); v,a,b=T[j]['best'][0]; e=T[j]['edge']; w=b-a
    f=lambda x,y:float(L(R,min(x,e[0]),max(y,e[1])))-v
    print(j,d['kind'],d['win'],'best',v,a,b,'edge',e[:2],'near:',{q:[round(f(a+s*q*w,b),12) for s in(-1,1)]+[round(f(a,b+s*q*w),12) for s in(-1,1)] for q in(1e-6,1e-3,.03)})
    F=found_for(sp.SurpyvalData(**kw)); print('   ',F.level,F.toward,F.exists,F.gap,[tuple(np.array(p[:2])/u)+(p[2],) for p in F.peaks][:4],T[j].get('err','')[:200])
