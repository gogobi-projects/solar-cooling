"""Tolerance corners and replay of single-layer baseline. Outputs are simulated DC energy."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from wear import folder, make_designs, init_worker, state


def run():
    designs = make_designs()
    jobs = []
    with ProcessPoolExecutor(max_workers=3,initializer=init_worker) as pool:
        for name, design in designs.items():
            for outer, inner in product((-3,0,3), (0,) if name=="single" else (-3,0,3)):
                x = design.copy()
                x[2:4] *= 1+np.array([outer,inner])/100
                jobs.append((name,outer,inner,pool.submit(state,x,0,True)))
        results = [(name,a,b,job.result().sum()) for name,a,b,job in jobs]
    table = pd.DataFrame(results,columns=["design","outer_pct","inner_pct","kWh_m2"])
    ref = np.load(folder/"wear_daily.npz")
    for row in table.query("outer_pct==0 and inner_pct==0").itertuples():
        np.testing.assert_allclose(row.kWh_m2,ref[row.design+"_0_1"].sum(),atol=1e-7,rtol=0)
    a = table.query("design=='single'").kWh_m2
    b = table.query("design=='graded'").kWh_m2
    print(table.to_string(index=False))
    print("gain range %",100*(b.min()/a.max()-1),100*(b.max()/a.min()-1))
    table.to_csv(folder/"wear_tolerance.csv",index=False)


if __name__=="__main__":
    run()
