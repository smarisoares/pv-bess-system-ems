# PV + BESS Energy Management: Rule-Based vs Day-Ahead MILP vs MPC

A small Python study of how to operate a battery energy storage system (BESS) in a
grid-connected photovoltaic (PV) installation under a time-of-use tariff.
It compares a classic rule, a day-ahead optimal schedule, and a Model Predictive
Control (MPC) loop that re-optimizes every 15 minutes as forecasts are corrected.

The case is a residential system in Salvador, Brazil: 6 kWp of PV and a 6 kWh / 3 kW battery,
under a tariff inspired by the Brazilian "white tariff" (peak 18:00–21:00).

![MPC operation](results/fig2_mpc_operation.png)

## Strategies

| Strategy | What it does |
| --- | --- |
| No battery | Reference case: PV only, grid covers the rest |
| Rule-based | Charges with PV surplus, discharges whenever PV is not enough; ignores prices |
| Day-ahead MILP | Optimizes the whole day once using forecasts, then follows the plan |
| MPC | At every 15-min step: measures SOC, corrects the forecast with the latest error, re-solves the MILP over the rest of the day and applies only the first decision |
| Perfect foresight | Same MILP with the real data, an ideal benchmark (not achievable in practice) |

All strategies are executed on the same *actual* day (real PV and load), and the grid covers any mismatch.

## Optimization model (MILP, Pyomo + HiGHS)

For each step *t* (Δt = 0.25 h):

- Power balance: `PV + P_import + P_discharge = Load + P_charge + P_export`
- Battery dynamics: `E[t+1] = E[t] + (η_ch·P_charge − P_discharge/η_dis)·Δt`
- Limits on SOC (10–95 %), battery power and grid power
- Binary variable that prevents simultaneous charging and discharging (this makes it a MILP)
- Objective: minimize import cost − export credit + battery degradation cost − value of the energy left at the end of the horizon (terminal value)

## Results (reference day)

| Strategy | Net cost [R$/day] | Saving vs no battery [R$] | Grid import at peak [kWh] | Self-sufficiency [%] |
| --- | --- | --- | --- | --- |
| No battery | 4.11 | 0.00 | 7.37 | 36.3 |
| Rule-based | 0.31 | 3.81 | 3.27 | 70.0 |
| Day-ahead MILP | 0.24 | 3.87 | 2.73 | 66.2 |
| MPC | −0.07 | 4.18 | 2.53 | 70.0 |
| Perfect foresight | −0.07 | 4.18 | 2.53 | 70.0 |

Over 30 simulated days with different clouds and load (`many_days.py`), the MPC achieved
**99.7 %** of the ideal saving, against **91.4 %** for the rule-based strategy and **91.9 %** for the
open-loop day-ahead schedule.

**Main observations**

- The rule-based strategy fills the battery early and then spends it in the late afternoon, before the
  peak tariff, so it still imports 3.3 kWh at peak price. It maximizes self-sufficiency, but not savings.
- The day-ahead schedule knows the tariff, but it trusts the forecast. When clouds reduce PV, it follows a
  plan that no longer fits the real day, and part of the advantage is lost.
- MPC combines both: it knows the tariff and corrects its plan with each new measurement, reaching almost
  the perfect-foresight result.
- Different KPIs can point to different "best" strategies (cost vs self-sufficiency), so an EMS must have
  a clear objective.

## How to run

```bash
pip install -r requirements.txt
python main.py        # reference day: KPIs table + figures in results/
python many_days.py   # 30-day robustness check (about 2 minutes)
```

## Files

- `data.py`: system parameters, PV/load profiles (forecast and actual), tariff
- `model.py`: the MILP scheduling model in Pyomo
- `strategies.py`: the five strategies and the execution on the actual day
- `main.py`: runs everything, computes KPIs, saves figures
- `many_days.py`: robustness check over 30 days

## Limitations and next steps

- Profiles are synthetic; the next step is to use measured inverter data from real installations.
- Simple forecast correction (the current error fades out over ~2 h); a proper PV/load forecaster would be more realistic.
- Single building; extending it to several buildings sharing resources would move toward an energy community / Positive Energy District.
- Battery degradation is a linear cost per kWh; a cycle-depth model would be more accurate.
- Values of the tariff are illustrative.

## Author

Mariana Souza Soares, Electrical Engineering undergraduate, Federal University of Bahia (UFBA).
