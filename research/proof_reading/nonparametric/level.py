import numpy as np, warnings
from surpyval.recurrent import PanelCountRegression, CauseSpecificPanelCountRegression
from surpyval.recurrent._panel_proof import has_maximum
from surpyval.recurrent.panel_count import panel_data
from surpyval.utils import no_maximum as nm
def show(name,x,i,n,Z):
    print("==",name)
    p=panel_data(np.array(x,float),i,np.array(n,float),np.array(Z,float).reshape(-1,1))
    for how in ("MLE","pseudo"): print(how,"has_maximum:",has_maximum(p,how))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=PanelCountRegression.fit(x=x,i=i,n=n,Z=np.array(Z,float).reshape(-1,1)); print("fit",m.maximum,m.maximum_exists,m.coef if hasattr(m,"coef") else "")
        except Exception as e: print("refused:",type(e).__name__,str(e)[:420])
show("level: unit 1 one event by 1, unit 2 three by 4",[1,4],[1,2],[1,3],[0,1])
show("no events",[1,4],[1,2],[0,0],[0,1])
show("nobody had counted one by the third's last inspection",[1,2,3],[1,2,3],[0,3,5],[0,1,0])
show("Theorem 22's example",[1,2],[1,2],[3,5],[1,0])
