"""Phoenix two-state search, fixed outer film. Las Vegas hourly replay."""
from transfer import (SITES, climate, prepare, compact_spectrum, optical_grid, estimate,
                      LOW, HIGH, NAMES, curve, energy, folder, wl, window)
from scipy.optimize import minimize
from patch_loss import wear, tables, project, retained, simulate, partial, np, pd, ProcessPoolExecutor

def search():
    weights = energy*wl*curve("Fig6_B_sim_enc.csv",100)[window]
    weights /= weights.sum()
    mesh = compact_spectrum(weights)
    site = prepare(climate(SITES[0]),weights)
    base = pd.read_csv(folder/"compensation_designs.csv",index_col=0).loc["clean"].to_numpy(copy=True)
    idx = [1,3]
    low,span = LOW[idx],HIGH[idx]-LOW[idx]
    def unpack(z):
        x = base.copy()
        x[idx] = low+span*z
        return x
    def score(z,area):
        x = unpack(z)
        bare = x.copy()
        bare[2] = 0
        return 100+estimate(x,(1-area)*optical_grid(x,mesh)+area*optical_grid(bare,mesh),site)
    z0 = (base[idx]-low)/span
    clean = score(z0,0)
    stacks = {"original":base}
    for name,area in [("light",.05),("target",.15),("heavy",.30),("capped",1.)]:
        constraints = [] if name!="capped" else [
            dict(type="ineq",fun=lambda z:score(z,0)-clean*.9995)]
        tries = [minimize(lambda z:-score(z,area),start,method="SLSQP",bounds=[(0,1)]*2,
                          constraints=constraints,options={"ftol":1e-10})
                 for start in [z0,[.95,.60]]]
        best = min((t for t in tries if t.success),key=lambda t:t.fun)
        if constraints:
            assert score(best.x,0)>=clean*.9995-1e-7
        stacks[name] = unpack(best.x)
        print(name,stacks[name],flush=True)
    pd.DataFrame.from_dict(stacks,orient="index",columns=NAMES).to_csv(folder/"redundancy_designs.csv")
    return stacks

def replay(item):
    name,x = item
    def optics(depth):
        return np.array([project(np.arange(91),tables(x,f,wear.weights,depth)[1],wear.site)
                         for f in np.linspace(0,1,21)])
    def dc(light):
        watts,_ = simulate(light,wear.site,x[4],.5,x[5],x[6],partial(retained,tau=3),hourly=True)
        return watts[wear.keep].reshape(-1,24).sum(axis=1)/1000
    intact = optics(0)
    age = np.clip((np.arange(len(wear.keep))-np.flatnonzero(wear.keep)[0]+.5)/wear.keep.sum(),0,1)
    results = {name+"_intact":dc(intact)}
    for depth,label in [(x[2],"full"),(90,"partial")]:
        scar = optics(depth)
        cases = {"gradual":.30*age}
        if label=="full":
            cases.update(exposed=1.,early=.30*np.minimum(10*age,1),
                         late=.30*np.maximum(10*age-9,0),mild=.10*age,severe=.60*age)
        for case,area in cases.items():
            results[name+"_"+label+"_"+case] = dc((1-area)*intact+area*scar)
        if label=="full":
            results[name+"_full_stress"] = dc((1-.3*age)*intact+.3*age*.99*scar)
    print(name,"done",flush=True)
    return results

if __name__=="__main__":
    stacks = search()
    daily = {}
    with ProcessPoolExecutor(max_workers=2,initializer=wear.init_worker) as pool:
        for result in pool.map(replay,stacks.items()):
            daily.update(result)
    np.testing.assert_allclose(daily["original_intact"],np.load(folder/"compensation_daily.npz")["clean_0"])
    np.savez_compressed(folder/"redundancy_daily.npz",**daily)
    pd.DataFrame({n:{k[len(n)+1:]:v.sum() for k,v in daily.items() if k.startswith(n+"_")}
                  for n in stacks}).to_csv(folder/"redundancy_dc.csv")
