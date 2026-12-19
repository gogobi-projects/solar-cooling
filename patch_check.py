"""Independent coarser replay, equal-area control and threshold check."""
from patch_loss import wear, folder, tables, project, retained, simulate, partial, np, pd
wear.init_worker()
x = pd.read_csv(folder/"compensation_designs.csv",index_col=0).loc["clean"].to_numpy(copy=True)
def film(thickness):
    y = x.copy()
    y[2] = thickness
    return np.array([project(np.arange(0,91,2),tables(y,f,wear.weights,0,angle_step=2)[1],wear.site)
                     for f in np.linspace(0,1,11)])
age = np.clip((np.arange(len(wear.keep))-np.flatnonzero(wear.keep)[0]+.5)/wear.keep.sum(),0,1)
def yield_dc(table):
    dc,_ = simulate(table,wear.site,8,.5,70,1.25,partial(retained,tau=3),hourly=True)
    return dc[wear.keep].sum()/1000
bare = film(0)
rows = []
for extra in (0,22):
    t = x[2]+extra
    initial = film(t)
    scar = film(t-150)
    for name,area,region,reject in [
        ("same_area",.30*age,bare,0),
        ("same_volume",60/t*age,bare,0),
        ("deep",.4*age,scar,0),
        ("threshold",.4*age,scar,.000748 if extra else 0)]:
        rows.append([extra,name,yield_dc(initial*(1-area)+region*area*(1-reject))])
r = pd.DataFrame(rows,columns=["added_nm","case","dc"]).pivot(index="case",columns="added_nm",values="dc")
r["gain_pct"] = 100*(r[22]/r[0]-1)
print(r)
assert r.loc["same_area","gain_pct"]<r.loc["same_volume","gain_pct"]<0
assert abs(r.loc["threshold","gain_pct"])<.002
r.to_csv(folder/"patch_check.csv")
