"""Scenario thresholds using the Las Vegas ERA5 history. No wear rate is inferred."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from durability import retained, tables, simulate, project, curve, energy, folder, wl, window
from historical import weather


def make_designs():
    graded = pd.read_csv(folder/"designs.csv",index_col=0).loc["shared"].to_numpy()
    reference = pd.read_csv(folder/"climate.csv").query("design=='single'").iloc[0]
    # Match pore size, spread and wettability. Zero thickness for the absent inner film.
    single = graded.copy()
    single[:4] = [reference.outer_porosity, 0, reference.outer_nm, 0]
    return {"single":single, "graded":graded}


def init_worker():
    global site, keep, weights
    local, sky, ground, rh = weather()
    site = sky,ground,rh["mid"]
    keep = (local.year>=2015)&(local.year<=2024)
    assert keep.sum()==87672
    weights = energy*wl*curve("Fig6_B_sim_enc.csv",100)[window]
    weights /= weights.sum()


def state(x, wear, fine):
    count, step = (21,1) if fine else (11,2)
    angles = np.arange(0,91,step)
    light = np.array([project(angles,tables(x,f,weights,wear,angle_step=step)[1],site)
                      for f in np.linspace(0,1,count)])
    dc, _ = simulate(light,site,x[4],.5,x[5],x[6],partial(retained,tau=3),hourly=True)
    return dc[keep].reshape(-1,24).sum(axis=1)/1000


def run():
    designs = make_designs()
    tasks = []
    with ProcessPoolExecutor(max_workers=3,initializer=init_worker) as pool:
        for name,x in designs.items():
            for wear in [*range(0,171,10),x[2]]:
                tasks.append((name,wear,False,pool.submit(state,x,wear,False)))
            for wear in (0,50,100,150):
                tasks.append((name,wear,True,pool.submit(state,x,wear,True)))
        results = {}
        for name,wear,fine,job in tasks:
            results[name,wear,fine] = job.result()
            print(name,wear,fine,flush=True)
    np.savez_compressed(folder/"wear_daily.npz",**{
        f"{name}_{wear}_{int(fine)}":data for (name,wear,fine),data in results.items()})
    analyze()


def analyze():
    archive = np.load(folder/"wear_daily.npz")
    states = {}
    for label in archive.files:
        name,wear,fine = label.split("_")
        states[name,float(wear),int(fine)] = archive[label]
    days = len(next(iter(states.values())))
    assert days==3653 and len(states)==46
    age = (np.arange(days)+.5)/days
    designs = make_designs()
    def annualized(name, final, stride=10, patch=False):
        # Interpolate daily energies at a linearly increasing loss of thickness.
        limit = designs[name][2]
        nodes = np.r_[np.arange(0,171,stride),limit]
        if patch:
            # Fraction of total area with outer layer completely removed.
            nodes = np.array([0.,limit])
        samples = np.array([states[name,n,0] for n in nodes])
        position = np.clip(final*age,0,limit)
        i = np.searchsorted(nodes,position,side="right").clip(1,len(nodes)-1)
        blend = (position-nodes[i-1])/(nodes[i]-nodes[i-1])
        return (1-blend)*samples[i-1,np.arange(days)]+blend*samples[i,np.arange(days)]
    single = annualized("single",0)
    graded = annualized("graded",0)
    print("pristine, kWh/m2",single.sum(),graded.sum(),"margin %",100*(graded.sum()/single.sum()-1))
    print("constant differential soiling threshold %",100*(1-single.sum()/graded.sum()))
    print("linear end loss threshold %",100*(graded-single).sum()/(graded@age))
    print("max optical resolution effect, %",max(abs(100*(y.sum()/states[n,w,0].sum()-1))
          for (n,w,f),y in states.items() if f))
    rows=[]
    for reference in (0,25,50,75,100):
        s = annualized("single",reference).sum()
        for stride in (10,20):
            def excess(end):
                return annualized("graded",end,stride).sum()-s
            limit=designs["graded"][2]
            threshold = brentq(excess,0,limit) if excess(limit)<0 else np.nan
            print("single wear, stride, graded crossover nm",reference,stride,threshold)
        for end in range(0,176,5):
            g = annualized("graded",end).sum()
            rows.append([reference,end,s,g,100*(g/s-1),100*(1-s/g)])
    patch_loss = (graded-annualized("graded",designs["graded"][2],patch=True)).sum()
    print("end patch fraction break-even", (graded-single).sum()/patch_loss)
    out=pd.DataFrame(rows,columns=["single_end_nm","graded_end_nm","single_kWh_m2","graded_kWh_m2",
                                    "graded_gain_pct","additional_constant_loss_limit_pct"])
    out.to_csv(folder/"wear.csv",index=False)


if __name__=="__main__":
    run()
