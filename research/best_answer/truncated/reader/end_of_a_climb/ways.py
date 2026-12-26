"""heavy.py's samples through the answers themselves (_flat, _ended): said to
rise or to be the top against the exact slope.  python ways.py KIND LAST SPREAD"""
import re
src=open(__file__.replace("ways.py","heavy.py")).read()
src=src.replace("if top is not None and top.size>1:","top_=top; top=getattr(top,'k',None)\n    if top is not None and top.size>1:").replace("    return top\nW._top","    return top_\nW._top").replace("top[1])[0]","top[1].k)[0]")
src=src.replace("got=W._slope(","way=W._flat(S,kind); told_=way is not None and (way.rises or way.top); early=W._early_in_every_group(S); BAD.append((seed,true,way.rises,way.top)) if told_ and ((way.rises and true<0) or (way.top and true>0 and not early)) else None; SAID.append(told_); got=W._slope(").replace("log=[];","log=[]; BAD=[]; SAID=[];").replace("rng.integers(8,24)","rng.integers(8,34)")
exec(compile(src+"\nprint('answers',sum(SAID),'wrong',BAD)",'ways','exec'))
