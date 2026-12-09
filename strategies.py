"""
Energy management strategies. Every strategy decides battery power for each
step; the decisions are then executed on the ACTUAL day (real PV and load),
and the grid covers any mismatch. This is a fair way to compare them.
"""
import numpy as np
from model import solve_schedule


def terminal_value(d):
    """Value of 1 kWh left in the battery at the end of the day [R$/kWh]:
    it would avoid buying 1 kWh at the off-peak price the next night."""
    return d["price_imp"].min()


def execute(p_bat_cmd, pv, load, params, dt):
    """Applies battery commands (positive = charge, negative = discharge) on
    the actual day, respecting SOC limits, and lets the grid balance the rest."""
    E = params["e_bat"]
    e = params["soc0"] * E
    n = len(pv)
    p_ch, p_dis, soc = np.zeros(n), np.zeros(n), [e]
    for t in range(n):
        if p_bat_cmd[t] >= 0:   # charge, limited by remaining space
            room = (params["soc_max"] * E - e) / (params["eta_ch"] * dt)
            p_ch[t] = min(p_bat_cmd[t], params["p_bat"], max(room, 0))
        else:                   # discharge, limited by stored energy
            avail = (e - params["soc_min"] * E) * params["eta_dis"] / dt
            p_dis[t] = min(-p_bat_cmd[t], params["p_bat"], max(avail, 0))
        e += (params["eta_ch"] * p_ch[t] - p_dis[t] / params["eta_dis"]) * dt
        soc.append(e)
    net = load + p_ch - p_dis - pv
    return dict(p_ch=p_ch, p_dis=p_dis, p_imp=np.maximum(net, 0),
                p_exp=np.maximum(-net, 0), soc=np.array(soc))


def no_battery(d, params, dt):
    return execute(np.zeros(len(d["pv_act"])), d["pv_act"], d["load_act"],
                   {**params, "p_bat": 0.0}, dt)


def rule_based(d, params, dt):
    """Classic self-consumption rule: store PV surplus, discharge when PV
    is not enough. Ignores prices. Decides step by step with real data."""
    cmd = d["pv_act"] - d["load_act"]          # + surplus -> charge, - deficit -> discharge
    return execute(cmd, d["pv_act"], d["load_act"], params, dt)


def day_ahead(d, params, dt, perfect=False):
    """Optimizes the whole day once (the day before) using forecasts,
    then follows that plan. perfect=True uses the real data (ideal benchmark)."""
    pv = d["pv_act"] if perfect else d["pv_fc"]
    load = d["load_act"] if perfect else d["load_fc"]
    e0 = params["soc0"] * params["e_bat"]
    plan = solve_schedule(pv, load, d["price_imp"], d["price_exp"], params, dt,
                          e0, terminal_value(d))
    return execute(plan["p_ch"] - plan["p_dis"], d["pv_act"], d["load_act"], params, dt)


def mpc(d, params, dt):
    """Model Predictive Control with a shrinking horizon (until the end of the day).
    At every step: measure the current SOC and the real PV/load, correct the
    forecast for the next hours, re-optimize, apply ONLY the first decision."""
    n = len(d["pv_act"])
    E = params["e_bat"]
    e = params["soc0"] * E
    cmd = np.zeros(n)
    for k in range(n):
        # Forecast correction: the error observed now fades out over ~2 hours
        decay = np.exp(-np.arange(n - k) * dt / 2.0)
        pv_err = d["pv_act"][k] - d["pv_fc"][k]
        load_err = d["load_act"][k] - d["load_fc"][k]
        pv = np.clip(d["pv_fc"][k:] + pv_err * decay, 0, None)
        load = np.clip(d["load_fc"][k:] + load_err * decay, 0.1, None)
        plan = solve_schedule(pv, load, d["price_imp"][k:], d["price_exp"][k:],
                              params, dt, e, terminal_value(d))
        cmd[k] = plan["p_ch"][0] - plan["p_dis"][0]
        # apply the first decision to the real system to get the next SOC
        step = execute(np.r_[cmd[k]], d["pv_act"][k:k+1], d["load_act"][k:k+1],
                       {**params, "soc0": e / E}, dt)
        e = step["soc"][-1]
    return execute(cmd, d["pv_act"], d["load_act"], params, dt)
