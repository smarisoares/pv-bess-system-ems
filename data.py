"""
Input data for one day of operation, 15-minute resolution (96 steps).

The profiles are synthetic but realistic for a residential PV + BESS system
in Salvador, Brazil. Tariff values are illustrative, inspired by the Brazilian
time-of-use "white tariff" (tarifa branca). Replace them with real data
(e.g., inverter monitoring exports) to study a real system.
"""
import numpy as np

DT = 0.25                    # time step [h] (15 min)
T = int(24 / DT)             # number of steps in one day
HOURS = np.arange(T) * DT    # time axis [h]

# ---------------- System parameters ----------------
PARAMS = {
    "pv_kwp": 6.0,           # PV peak power [kWp]
    "e_bat": 6.0,            # battery capacity [kWh]
    "p_bat": 3.0,            # max charge/discharge power [kW]
    "soc_min": 0.10,         # min state of charge [fraction]
    "soc_max": 0.95,         # max state of charge [fraction]
    "soc0": 0.50,            # initial state of charge [fraction]
    "eta_ch": 0.95,          # charging efficiency
    "eta_dis": 0.95,         # discharging efficiency
    "c_deg": 0.05,           # battery degradation cost [R$/kWh discharged]
    "p_grid_max": 15.0,      # grid connection limit [kW]
}


def pv_profile(kwp, seed=1):
    """Returns (forecast, actual) PV generation [kW].
    Forecast = clear-sky bell curve. Actual = forecast with passing clouds."""
    rng = np.random.default_rng(seed)
    sunrise, sunset = 5.5, 17.75
    x = np.clip((HOURS - sunrise) / (sunset - sunrise), 0, 1)
    clear_sky = 0.82 * kwp * np.sin(np.pi * x) ** 1.3
    forecast = clear_sky * 0.95                      # forecaster expects a mostly clear day
    # clouds: smoothed random attenuation, stronger in the afternoon
    noise = rng.normal(0, 0.25, T)
    cloud = np.convolve(noise, np.ones(6) / 6, mode="same")
    attenuation = np.clip(1 - np.abs(cloud) * (1 + (HOURS > 12)), 0.35, 1.0)
    actual = clear_sky * attenuation
    return forecast, actual


def load_profile(seed=2):
    """Returns (forecast, actual) household load [kW]: base load,
    morning peak and a strong evening peak (typical in Brazil)."""
    rng = np.random.default_rng(seed)
    base = 0.45
    morning = 0.9 * np.exp(-((HOURS - 7.0) / 1.0) ** 2)
    midday = 0.5 * np.exp(-((HOURS - 12.5) / 1.5) ** 2)
    evening = 2.6 * np.exp(-((HOURS - 19.5) / 1.6) ** 2)
    forecast = base + morning + midday + evening
    actual = forecast * (1 + rng.normal(0, 0.12, T))
    return forecast, np.clip(actual, 0.2, None)


def tariff():
    """Time-of-use import price and export credit [R$/kWh]."""
    price_imp = np.full(T, 0.62)                         # off-peak
    price_imp[(HOURS >= 17) & (HOURS < 18)] = 0.95       # intermediate
    price_imp[(HOURS >= 21) & (HOURS < 22)] = 0.95       # intermediate
    price_imp[(HOURS >= 18) & (HOURS < 21)] = 1.45       # peak
    price_exp = np.full(T, 0.45)                         # credit for exported energy
    return price_imp, price_exp


def get_day(seed=0):
    """seed=0 is the reference day; other seeds give other weather/load days."""
    pv_fc, pv_act = pv_profile(PARAMS["pv_kwp"], seed=1 + 10 * seed)
    load_fc, load_act = load_profile(seed=2 + 10 * seed)
    price_imp, price_exp = tariff()
    return dict(pv_fc=pv_fc, pv_act=pv_act, load_fc=load_fc, load_act=load_act,
                price_imp=price_imp, price_exp=price_exp)
