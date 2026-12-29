"""The whole numbers in CountsOddsTwo.lean: run from the root of the repository."""
import sys

src=open('./research/best_answer/counts/po_two_peaks_enclosed.py').read().split('if __name__')[0]
exec(src)
from fractions import Fraction as Fr
from mpmath import exp, log, nint
S=2**80
out=[]
for name,st in (("low",("-16.3965", "5.1392", "3.2229")),("high",("-6.4557", "3.7242", "0.1422"))):
    p=polished(st)
    P=[int(nint(v*S)) for v in p]
    a,b,be=p
    base=lambda k: exp(exp(a+b*log(k)))-1
    L=lambda v:int(nint(log(v)*S))
    g=[L(mpf(3)),L(mpf(4)),L(mpf(6)),L(mpf(7)),L(base(4)),L(1+exp(be*mpf('2.9'))*base(4)),L(base(7)-base(6)),L(1+exp(be*mpf('2.7'))*base(7)),L(1+exp(be*mpf('2.7'))*base(6)),L(1+exp(be*mpf('2.1'))*base(3)),L(base(7)),L(1+exp(be*mpf('2.3'))*base(7))]
    H=log_likelihood(jets(p,mpf(0))).h
    c=[[int(nint((bottom(H[i][j])+top(H[i][j]))/2*10**8)) for j in range(3)] for i in range(3)]
    f=log_likelihood(jets(p,mpf(0))).f
    # LDL of -(C) - m'
    m=Fr(107,100000)
    A=[[Fr(-c[i][j],10**8)-(m if i==j else 0) for j in range(3)] for i in range(3)]
    D1=A[0][0]; l1=A[0][1]/D1; l2=A[0][2]/D1
    B11=A[1][1]-D1*l1*l1; B12=A[1][2]-D1*l1*l2; B22=A[2][2]-D1*l2*l2
    D2=B11; l3=B12/D2; D3=B22-D2*l3*l3
    print(name,P,g,c,float(D1),float(D2),float(D3),mp.nstr(bottom(f),15),file=sys.stderr)
    out.append((name,P,g,c,(D1,l1,l2,D2,l3,D3),f))
import pickle
q=lambda x:f"({x.numerator} / {x.denominator})"
for (name,P,g,c,ldl,f) in out:
    D1,l1,l2,D2,l3,D3=ldl
    print(f"/-- The middle of the ball around the {name}er peak, in units of `2^-80`, and guesses of the twelve logs there. -/")
    print(f"def {name}Mid : ℤ × ℤ × ℤ := ({P[0]}, {P[1]}, {P[2]})\n")
    print(f"def {name}Logs : Guess := ⟨{', '.join(map(str,g))}⟩\n")
    print(f"/-- The second derivatives there, in units of `10^-8`. -/")
    print(f"def {name}Bend : Bend := ⟨{c[0][0]}, {c[0][1]}, {c[0][2]}, {c[1][1]}, {c[1][2]}, {c[2][2]}⟩\n")
    print(f"LDL {name}: {q(D1)}|{q(l1)}|{q(l2)}|{q(D2)}|{q(l3)}|{q(D3)}")
