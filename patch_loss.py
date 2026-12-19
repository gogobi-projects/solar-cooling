"""Equal solid-volume removal on two outer films of equal porosity."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import numpy as np
import pandas as pd
import wear
from wear import folder, tables, project, retained, simulate

def evaluate(extra):
    x = pd.read_csv(folder/"compensation_designs.csv",index_col=0).loc["clean"].to_numpy(copy=True)
    x[2] += extra
    def optics(depth):
        assert 0 <= depth <= x[2]
        return np.array([project(np.arange(91),tables(x,f,wear.weights,depth)[1],wear.site)
                         for f in np.linspace(0,1,21)])
    def dc(light):
        watts,_ = simulate(light,wear.site,x[4],.5,x[5],x[6],partial(retained,tau=3),hourly=True)
        return watts[wear.keep].sum()/1000
    intact = optics(0)
    initial = dc(intact)
    if extra==0:
        reference = np.load(folder/"compensation_daily.npz")["clean_0"].sum()
        np.testing.assert_allclose(initial,reference,rtol=1e-10)
    age = np.clip((np.arange(len(wear.keep))-np.flatnonzero(wear.keep)[0]+.5)/wear.keep.sum(),0,1)
    rows = []
    for depth in [60,90,120,150,x[2]]:
        scar = optics(depth)
        name = "through" if depth==x[2] else str(depth)
        for path,frac in [("linear",age),("early",np.minimum(10*age,1)),("late",np.maximum(10*age-9,0))]:
            for end in ([20,40,60] if path=="linear" else [60]):
                area = end*frac/depth
                assert area.max()<=1
                np.testing.assert_allclose(area*depth,end*frac)
                light = (1-area)*intact+area*scar
                total = dc(light)
                # Additional broadband rejection on scars only, both useful light and heat.
                stressed = dc(light-.01*area*scar)
                assert stressed < total
                rows.append([extra,name,depth,path,end,end/depth,initial,total,stressed])
        print(extra,name,flush=True)
    return rows

if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=2,initializer=wear.init_worker) as pool:
        rows = sum(pool.map(evaluate,[0,22]),[])
    frame = pd.DataFrame(rows,columns=["added_nm","scar","depth_nm","path","mean_loss_nm",
                                     "end_area","intact_dc","dc","dc_1pct_rejected"])
    frame.to_csv(folder/"patch_loss.csv",index=False)
