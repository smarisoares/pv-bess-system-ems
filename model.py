"""
Optimization model (MILP) for scheduling a battery in a PV system.

Decision variables per time step t:
  p_ch[t], p_dis[t]  battery charge / discharge power [kW]
  p_imp[t], p_exp[t] grid import / export power [kW]
  soc[t]             stored energy [kWh]
  u[t]               binary: 1 = charging allowed, 0 = discharging allowed

Objective: minimize  sum_t ( price_imp*p_imp - price_exp*p_exp + c_deg*p_dis ) * dt
                      - v_end * soc[end]
The last term gives a value to the energy left in the battery at the end of the
horizon, so the optimizer does not simply empty it (terminal cost, common in MPC).
"""
import numpy as np
import pyomo.environ as pyo


def solve_schedule(pv, load, price_imp, price_exp, params, dt,
                   e_start, v_end):
    """Solves the scheduling problem over len(pv) steps.

    e_start : energy in the battery at the start [kWh]
    v_end   : value of each kWh left in the battery at the end [R$/kWh]
    Returns a dict of numpy arrays with the optimal schedule.
    """
    n = len(pv)
    E = params["e_bat"]
    m = pyo.ConcreteModel()
    m.T = pyo.RangeSet(0, n - 1)
    m.S = pyo.RangeSet(0, n)          # SOC is defined at the step boundaries

    m.p_ch = pyo.Var(m.T, bounds=(0, params["p_bat"]))
    m.p_dis = pyo.Var(m.T, bounds=(0, params["p_bat"]))
    m.p_imp = pyo.Var(m.T, bounds=(0, params["p_grid_max"]))
    m.p_exp = pyo.Var(m.T, bounds=(0, params["p_grid_max"]))
    m.soc = pyo.Var(m.S, bounds=(params["soc_min"] * E, params["soc_max"] * E))
    m.u = pyo.Var(m.T, domain=pyo.Binary)

    # 1) Power balance: generation + import + discharge = load + charge + export
    m.balance = pyo.Constraint(m.T, rule=lambda m, t:
        pv[t] + m.p_imp[t] + m.p_dis[t] == load[t] + m.p_ch[t] + m.p_exp[t])

    # 2) Battery energy dynamics (with losses)
    m.dyn = pyo.Constraint(m.T, rule=lambda m, t:
        m.soc[t + 1] == m.soc[t]
        + (params["eta_ch"] * m.p_ch[t] - m.p_dis[t] / params["eta_dis"]) * dt)

    # 3) No simultaneous charge and discharge (this is what makes it a MILP)
    m.ch_lim = pyo.Constraint(m.T, rule=lambda m, t: m.p_ch[t] <= params["p_bat"] * m.u[t])
    m.dis_lim = pyo.Constraint(m.T, rule=lambda m, t: m.p_dis[t] <= params["p_bat"] * (1 - m.u[t]))

    # 4) Initial state of charge (measured)
    m.soc[0].fix(e_start)

    m.cost = pyo.Objective(sense=pyo.minimize, expr=sum(
        (price_imp[t] * m.p_imp[t] - price_exp[t] * m.p_exp[t]
         + params["c_deg"] * m.p_dis[t]) * dt for t in m.T)
        - v_end * m.soc[n])

    res = pyo.SolverFactory("appsi_highs").solve(m)
    assert res.solver.termination_condition == pyo.TerminationCondition.optimal

    get = lambda v, idx: np.array([pyo.value(v[i]) for i in idx])
    return dict(p_ch=get(m.p_ch, m.T), p_dis=get(m.p_dis, m.T),
                p_imp=get(m.p_imp, m.T), p_exp=get(m.p_exp, m.T),
                soc=get(m.soc, m.S), cost=pyo.value(m.cost))
