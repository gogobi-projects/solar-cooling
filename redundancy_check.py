"""Coarser independent hourly crossover check on original and 15% design."""
from redundancy import wear, folder, np, pd, retained, simulate, tables, project, partial
from scipy.optimize import brentq
wear.init_worker()
def optics(x,depth):
    return np.array([project(np.arange(0,91,2),tables(x,f,wear.weights,depth,angle_step=2)[1],wear.site)
                     for f in np.linspace(0,1,11)])
def dc(light):
    watts,_ = simulate(light,wear.site,8,.5,70,1.25,partial(retained,tau=3),hourly=True)
    return watts[wear.keep].sum()/1000
age = np.clip((np.arange(len(wear.keep))-np.flatnonzero(wear.keep)[0]+.5)/wear.keep.sum(),0,1)
stacks = pd.read_csv(folder/"redundancy_designs.csv",index_col=0)
pairs = []
for name in ["original","target"]:
    x = stacks.loc[name].to_numpy()
    pairs.append((optics(x,0),optics(x,x[2])))
def total(i,end,rejection=0):
    intact,scar = pairs[i]
    return dc((1-age*end)*intact+age*end*(1-rejection)*scar)
def delta(end):
    return total(1,end)-total(0,end)
cross = brentq(delta,0,.3,xtol=.00001)
ref = total(0,.30)
threshold = brentq(lambda r:total(1,.30,r)-ref,0,.05,xtol=.000001)
print(cross,threshold,flush=True)
pd.DataFrame([dict(end_fraction=cross,extra_rejection=threshold,base=ref,target=total(1,.30))]).to_csv(folder/"redundancy_check.csv",index=False)
