"""
Robustness check: runs the strategies on 30 different days (different clouds
and load noise) and reports the average daily saving of each strategy.
Usage:  python many_days.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import DT, PARAMS, get_day
import strategies as st
from main import kpis

N_DAYS = 30
names = ["Rule-based", "Day-ahead MILP", "MPC", "Perfect foresight"]
savings = {n: [] for n in names}
for s in range(N_DAYS):
    d = get_day(seed=s)
    base = kpis(st.no_battery(d, PARAMS, DT), d, PARAMS)["Cost [R$]"]
    runs = {"Rule-based": st.rule_based(d, PARAMS, DT),
            "Day-ahead MILP": st.day_ahead(d, PARAMS, DT),
            "MPC": st.mpc(d, PARAMS, DT),
            "Perfect foresight": st.day_ahead(d, PARAMS, DT, perfect=True)}
    for n, r in runs.items():
        savings[n].append(base - kpis(r, d, PARAMS)["Cost [R$]"])
    print(f"day {s + 1}/{N_DAYS}")

df = pd.DataFrame(savings)
ideal = df["Perfect foresight"]
summary = pd.DataFrame({
    "Mean daily saving [R$]": df.mean(),
    "Std [R$]": df.std(),
    "Share of ideal saving [%]": 100 * df.sum() / ideal.sum(),
})
print("\n", summary.round(2))
summary.round(3).to_csv("results/many_days_summary.csv")

fig, ax = plt.subplots(figsize=(8, 4))
ax.boxplot([df[n] for n in names], tick_labels=names)
ax.set_ylabel("Daily saving vs no battery [R$]")
ax.set_title(f"Savings over {N_DAYS} simulated days")
ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig("results/fig4_many_days.png", dpi=150)
