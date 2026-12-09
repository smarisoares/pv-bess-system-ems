"""
Runs all strategies on the same day, computes KPIs and saves figures.
Usage:  python main.py
"""
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import DT, HOURS, PARAMS, get_day
import strategies as st


def kpis(r, d, params):
    pv, load = d["pv_act"], d["load_act"]
    cost = np.sum(d["price_imp"] * r["p_imp"] - d["price_exp"] * r["p_exp"]) * DT
    deg = params["c_deg"] * r["p_dis"].sum() * DT
    peak = d["price_imp"] >= 1.45
    usable = (params["soc_max"] - params["soc_min"]) * params["e_bat"]
    # Energy left in (or taken from) the battery at the end of the day has a value:
    # it is valued at the off-peak price, so strategies are compared fairly.
    soc_change = (r["soc"][-1] - r["soc"][0]) * st.terminal_value(d)
    return {
        "Cost [R$]": cost + deg - soc_change,
        "Grid import [kWh]": r["p_imp"].sum() * DT,
        "Import at peak [kWh]": r["p_imp"][peak].sum() * DT,
        "Export [kWh]": r["p_exp"].sum() * DT,
        "PV self-consumption [%]": 100 * (1 - r["p_exp"].sum() / pv.sum()),
        "Self-sufficiency [%]": 100 * (1 - r["p_imp"].sum() / load.sum()),
        "Battery cycles [-]": r["p_dis"].sum() * DT / usable,
        "Round-trip losses [kWh]": (r["p_ch"].sum() - r["p_dis"].sum()) * DT
                                    - (r["soc"][-1] - r["soc"][0]),
    }


def main():
    d = get_day()
    runs = {
        "No battery": lambda: st.no_battery(d, PARAMS, DT),
        "Rule-based": lambda: st.rule_based(d, PARAMS, DT),
        "Day-ahead MILP": lambda: st.day_ahead(d, PARAMS, DT),
        "MPC": lambda: st.mpc(d, PARAMS, DT),
        "Perfect foresight": lambda: st.day_ahead(d, PARAMS, DT, perfect=True),
    }
    res, rows = {}, {}
    for name, fn in runs.items():
        t0 = time.time()
        res[name] = fn()
        rows[name] = kpis(res[name], d, PARAMS)
        print(f"{name:18s} done in {time.time() - t0:5.1f} s")

    table = pd.DataFrame(rows).T
    base = table.loc["No battery", "Cost [R$]"]
    table["Saving vs no battery [R$]"] = base - table["Cost [R$]"]
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    print("\n", table.round(2))
    table.round(3).to_csv("results/kpis.csv")

    # ---------- Figure 1: inputs ----------
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax[0].plot(HOURS, d["pv_fc"], "--", c="orange", label="PV forecast")
    ax[0].plot(HOURS, d["pv_act"], c="orange", label="PV actual")
    ax[0].plot(HOURS, d["load_fc"], "--", c="tab:blue", label="Load forecast")
    ax[0].plot(HOURS, d["load_act"], c="tab:blue", label="Load actual")
    ax[0].set_ylabel("Power [kW]"); ax[0].legend(ncol=2); ax[0].grid(alpha=.3)
    ax[0].set_title("Inputs: PV generation, load and time-of-use tariff")
    ax[1].step(HOURS, d["price_imp"], where="post", label="Import price")
    ax[1].step(HOURS, d["price_exp"], where="post", label="Export credit")
    ax[1].set_ylabel("R$/kWh"); ax[1].set_xlabel("Hour of day")
    ax[1].legend(); ax[1].grid(alpha=.3); ax[1].set_xticks(range(0, 25, 2))
    fig.tight_layout(); fig.savefig("results/fig1_inputs.png", dpi=150)

    # ---------- Figure 2: MPC operation ----------
    r = res["MPC"]
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax[0].plot(HOURS, d["load_act"], c="k", lw=1.5, label="Load")
    ax[0].fill_between(HOURS, d["pv_act"], step=None, alpha=.35, color="orange", label="PV")
    ax[0].bar(HOURS, r["p_dis"], width=DT, align="edge", color="tab:green", alpha=.8, label="Battery discharge")
    ax[0].bar(HOURS, -r["p_ch"], width=DT, align="edge", color="tab:purple", alpha=.8, label="Battery charge")
    ax[0].bar(HOURS, r["p_imp"], width=DT, align="edge", bottom=r["p_dis"], color="tab:red", alpha=.5, label="Grid import")
    ax[0].axvspan(18, 21, color="red", alpha=.07)
    ax[0].set_ylabel("Power [kW]"); ax[0].legend(ncol=3, fontsize=8); ax[0].grid(alpha=.3)
    ax[0].set_title("MPC operation on the actual day (red band = peak tariff)")
    soc_h = np.r_[HOURS, 24]
    for name, c in [("Rule-based", "tab:gray"), ("Day-ahead MILP", "tab:blue"),
                    ("MPC", "tab:green"), ("Perfect foresight", "k")]:
        ax[1].plot(soc_h, 100 * res[name]["soc"] / PARAMS["e_bat"], c=c,
                   ls=":" if name == "Perfect foresight" else "-", label=name)
    ax[1].axvspan(18, 21, color="red", alpha=.07)
    ax[1].set_ylabel("SOC [%]"); ax[1].set_xlabel("Hour of day")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3); ax[1].set_xticks(range(0, 25, 2))
    fig.tight_layout(); fig.savefig("results/fig2_mpc_operation.png", dpi=150)

    # ---------- Figure 3: cost comparison ----------
    fig, ax = plt.subplots(figsize=(8, 4))
    names = list(table.index)
    bars = ax.bar(names, table["Cost [R$]"], color=["#999", "#777", "tab:blue", "tab:green", "k"])
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h, f"{h:.2f}", ha="center",
                va="bottom" if h >= 0 else "top", fontsize=9)
    ax.axhline(0, c="k", lw=.8)
    ax.set_ylabel("Net daily cost [R$] (negative = net revenue)")
    ax.set_title("Daily operating cost by strategy"); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig("results/fig3_costs.png", dpi=150)


if __name__ == "__main__":
    main()
