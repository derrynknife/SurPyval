import re,warnings,surpyval as sp,surpyval.recurrent,tomllib; warnings.simplefilter("ignore")
d=tomllib.load(open("/home/user/wt-rf/surpyval/tests/conformance/proof_record.toml","rb"))
def walk(o,k=""):
    if isinstance(o,dict):
        for a,b in o.items(): yield from walk(b,a)
    elif isinstance(o,list):
        for b in o: yield from walk(b,k)
    elif isinstance(o,str) and "sp.recurrent" in o and "frailty" in o.lower(): yield k,o
for k,s in walk(d):
    try: m=eval(s); print(k,m.maximum,m.maximum_exists,s[13:110])
    except Exception as e: print(k,type(e).__name__,str(e)[:70],s[13:110])
