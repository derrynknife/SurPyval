import sys,json,runpy
# the five samples of far.py whose failed search was renamed
src=open('far.py').read().replace("for s in range(part,100000,2):","for s in (310,):").replace("if time.time()-T>secs: break","pass")
exec(compile(src,'far','exec'))
