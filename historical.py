"""Fixed-pair hindcast using Open-Meteo historical ERA5, local standard time."""
import json
from urllib.request import urlopen

import numpy as np
import pandas as pd
import pvlib

from peaks import curve, energy, folder, hourly, optics_at, window, wl

URL = "https://archive-api.open-meteo.com/v1/archive?latitude=36.08&longitude=-115.15&start_date=2014-12-20&end_date=2025-01-01&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,shortwave_radiation,direct_normal_irradiance,diffuse_radiation&wind_speed_unit=ms&timezone=GMT&models=era5"
PAIRS = [(.125,3.45),(.18,2.95)]


def weather():
    path = folder/"vegas_era5.json"
    if not path.exists():
        with urlopen(URL,timeout=90) as source:
            payload = source.read()
        json.loads(payload)
        path.write_bytes(payload)
    raw = json.loads(path.read_bytes())
    assert raw["utc_offset_seconds"] == 0
    data = pd.DataFrame(raw["hourly"])
    times = pd.DatetimeIndex(pd.to_datetime(data.pop("time"),utc=True))
    assert times.equals(pd.date_range("2014-12-20","2025-01-01 23:00",freq="h",tz="UTC"))
    assert np.isfinite(data).all().all() and data.relative_humidity_2m.between(0,100).all()
    # Radiation fields average the preceding hour. Meteorological fields are instantaneous.
    mid = times[1:]-pd.Timedelta(minutes=30)
    local = mid.tz_convert("Etc/GMT+8").tz_localize(None)
    sun = pvlib.solarposition.get_solarposition(mid,36.08,-115.15,altitude=raw["elevation"])
    zen, az = sun.apparent_zenith.to_numpy(), sun.azimuth.to_numpy()
    aoi = pvlib.irradiance.aoi(30,180,zen,az)
    ghi,dni,dhi = data.iloc[1:][["shortwave_radiation","direct_normal_irradiance",
                                 "diffuse_radiation"]].to_numpy().T
    assert np.min([ghi,dni,dhi]) >= 0
    residual = ghi-dhi-dni*np.maximum(0,np.cos(np.radians(zen)))
    print("GHI closure MAE W/m2",abs(residual).mean(),flush=True)
    assert abs(residual).mean() < 10
    poa = pvlib.irradiance.get_total_irradiance(30,180,zen,az,dni,ghi,dhi,albedo=.2)
    air, wind, humidity = data[["temperature_2m","wind_speed_10m","relative_humidity_2m"]].to_numpy().T
    def midpoint(values):
        return (values[1:]+values[:-1])/2
    sky = aoi,poa["poa_direct"],poa["poa_diffuse"],midpoint(air),midpoint(wind)
    assert np.isfinite(sky).all()
    return local, sky, poa["poa_ground_diffuse"], {
        "mid":midpoint(humidity)/100, "start":humidity[:-1]/100, "end":humidity[1:]/100}


def airport_rh(local, fallback):
    path = folder/"vegas_asos.csv"
    if not path.exists():
        with urlopen("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=LAS&network=NV_ASOS&data=relh&year1=2014&month1=12&day1=20&year2=2025&month2=1&day2=2&tz=Etc%2FUTC&format=onlycomma&latlon=no&elev=no&missing=M&trace=T&direct=no&report_type=3", timeout=90) as remote:
            path.write_bytes(remote.read())
    d = pd.read_csv(path, na_values=["M"])
    assert d.station.eq("LAS").all()
    obs = d.set_index(pd.to_datetime(d.valid, utc=True)).relh.dropna()/100
    obs = obs[obs.between(0,1)].groupby(level=0).mean().sort_index()
    utc = local.tz_localize("Etc/GMT+8").tz_convert("UTC")
    positions = obs.index.searchsorted(utc)
    left = np.clip(positions-1,0,len(obs)-1)
    right = np.clip(positions,0,len(obs)-1)
    gaps = (obs.index[right]-obs.index[left]).total_seconds().to_numpy()
    elapsed = (utc-obs.index[left]).total_seconds().to_numpy()
    valid = (gaps>0) & (gaps<=10800)
    rh = fallback.copy()
    values = obs.to_numpy()
    rh[valid] = values[left[valid]] + (values[right[valid]]-values[left[valid]])*elapsed[valid]/gaps[valid]
    mask = (local.year>=2015)&(local.year<=2024)
    print("ERA5 fallback hours",sum(mask & ~valid),"of",sum(mask))
    print("Hours >=95% RH, airport and ERA5",sum(mask & (rh>=.95)),sum(mask & (fallback>=.95)))
    return rh


def run():
    index, sky, ground, humidities = weather()
    humidities["airport"] = airport_rh(index,humidities["mid"])
    site = sky,ground,humidities["mid"]
    weights = energy*wl*curve("Fig6_B_sim_enc.csv",100)[window]
    weights /= weights.sum()
    design = pd.read_csv(folder/"challengers.csv",index_col=0).loc["wide"].to_numpy()
    powers = {}
    for radius in (5.,3.45,2.95):
        print("radius",radius,flush=True)
        light = optics_at(radius,design,site,weights,41,.5)
        for escape,small in PAIRS:
            if radius not in (small,5.):
                continue
            for name,rh in humidities.items():
                dc,_ = hourly(light,radius,escape,(sky,ground,rh),design)
                powers[radius,escape,name] = dc
        del light
    rows = []
    events = []
    for escape,small in PAIRS:
        for name in humidities:
            larger = powers[5.,escape,name]
            smaller = powers[small,escape,name]
            delta = pd.Series(larger-smaller,index=index)
            daily = delta.resample("D").sum().loc["2015":"2024"]
            assert len(daily)==3653
            for year in range(2015,2025):
                days = daily[daily.index.year==year]
                mask = index.year==year
                assert mask.sum()==24*len(days)
                margin = days.sum()
                np.testing.assert_allclose(margin,larger[mask].sum()-smaller[mask].sum(),atol=1e-7)
                flips = (margin-days)*margin<0
                rows.append([escape,small,name,year,smaller[mask].sum()/1000,larger[mask].sum()/1000,
                             margin,100*margin/smaller[mask].sum(),flips.sum(),days.idxmax().date(),days.max()])
                if name in ("mid","airport"):
                    events.extend([escape,name,date.date(),v,bool(flips[date])] for date,v in days.items())
    results = pd.DataFrame(rows,columns=["escape","small_nm","RH_timing","year","small_kWh_m2",
        "large_kWh_m2","large_advantage_Wh_m2","advantage_pct","single_day_flips","top_day","top_day_Wh_m2"])
    results.to_csv(folder/"historical.csv",index=False)
    pd.DataFrame(events,columns=["escape","RH_timing","date","large_advantage_Wh_m2","omission_flips"]).to_csv(
        folder/"historical_days.csv",index=False)
    print(results.pivot(index="year",columns=["escape","RH_timing"],values="large_advantage_Wh_m2").round(3))
    print(results.query("RH_timing=='mid'").groupby("escape").single_day_flips.value_counts())


if __name__=="__main__":
    run()
