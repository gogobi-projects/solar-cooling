"""How much less damage on the original matches the redesign?"""
from redundancy import wear, folder, np, pd, retained, simulate, tables, project, partial
from scipy.optimize import brentq
wear.init_worker()
x = pd.read_csv(folder/"redundancy_designs.csv",index_col=0).loc["original"].to_numpy()
def grid(depth):
    return np.array([project(np.arange(91),tables(x,f,wear.weights,depth)[1],wear.site)
                     for f in np.linspace(0,1,21)])
a,b = grid(0),grid(x[2])
age = np.clip((np.arange(len(wear.keep))-np.flatnonzero(wear.keep)[0]+.5)/wear.keep.sum(),0,1)
ref = pd.read_csv(folder/"redundancy_dc.csv",index_col=0).loc["full_gradual"]
def dc(end):
    watts,_ = simulate(a+(b-a)*(age*end),wear.site,8,.5,70,1.25,partial(retained,tau=3),hourly=True)
    return watts[wear.keep].sum()/1000
np.testing.assert_allclose(dc(.30),ref.original,rtol=1e-9)
end = brentq(lambda e:dc(e)-ref.target,.1,.3,xtol=1e-6)
print(end,dc(end),ref.target)
pd.DataFrame([dict(original_end=end,target_end=.30,dc=ref.target)]).to_csv(folder/"redundancy_control.csv",index=False)
