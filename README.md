# F1 2026 clipping detector

This tool works out the power reaching the wheels from public F1 telemetry, using nothing more than speed and Newton's second law. It then reads that power against two reference levels: the most the 2026 rules allow, and what the engine alone can give. The difference shows where each car stops using electric power on each straight. I ran it on eight drivers' fastest laps in 2026 Monza qualifying.

**Results (Monza qualifying, 5 September 2026):**

- **Every car finished its lap 11–23 km/h slower than it started it.** On the final run from Parabolica to the line, the power at the wheels sits at the engine-only level for all eight drivers. In other words, nobody was using electric power on the last straight of their lap.
- **On the main straight, electric power runs out well before Turn 1.** Power peaks at about 700 kW near the line. For the four cars without a tow, it then falls more than 100 kW below the regulated maximum between **426 and 502 m**, which is **290–375 m before the braking point**. By the end of the straight it is down to about 400 kW, roughly what the engine produces alone.
- **Same engine, different energy plans.** Norris kept electric power 63 m further down the main straight than Piastri (491 m against 428 m), and finished his lap 5 km/h faster at the line (291 km/h against 286 km/h).
- **The validation:** on 50 synthetic laps with known answers, every straight was labelled correctly.

![Main straight](figures/monza_main_straight.png)

![Line speeds](figures/monza_line_speeds.png)

## Method

On a full-throttle straight, power at the wheels is

```
P = v * (m_eff * dv/dt + 1/2 * rho * CdA * v^2 + Crr * m * g)
```

| Symbol | Value | Source |
| --- | --- | --- |
| m | 768 kg + 10 kg fuel | 2026 minimum mass (car + driver); qualifying fuel is my assumption |
| m_eff | 1.04 m | assumption: adds the inertia of spinning parts |
| rho | 1.127–1.129 kg/m³ | ideal gas, using session pressure (994.5 mbar) and air temperature (~34 °C) |
| CdA | 1.0 m² (range 0.9–1.1) | see below |
| Crr | 0.015 | assumption, ~1–2% of total power |
| eta | 0.95 | assumption: drivetrain efficiency |

**Reference levels.** The engine-only level is E = 0.95 × 400 = 380 kW. The regulated maximum is R(v) = 0.95 × (400 + MGU-K cap). The cap is 350 kW up to 290 km/h, then falls to zero at 345 km/h, following rule C5.2.8: 1800 − 5v up to 340 km/h, then 6900 − 20v.

**Labels for the end of each straight:**

| Label | Meaning |
| --- | --- |
| no deployment | peak power never more than 50 kW above E |
| taper only | ends above E + 50 kW and never falls 100 kW below R |
| partial fade | falls 100 kW below R, but still ends above E + 50 kW |
| clip | ends within ±50 kW of E: MGU-K stopped adding power |
| super clip | ends more than 50 kW below E: MGU-K harvesting at full throttle |

**The "fade point"** is where power first stays more than 100 kW below R for three samples in a row (0.75 s).

### What changed between synthetic and real data

The first version fitted CdA from the data. Between 180 and 280 km/h it assumed constant power, and fitted one shared CdA plus a separate power level for each straight. On synthetic laps it worked: CdA came out at 0.869 against a true 0.85, every straight was labelled correctly, and clips were located to within ±70 m in 95% of cases. On real Monza laps it failed, giving CdA = 0.0–0.4 m². The reason is that 2026 teams don't hold deployment constant while accelerating, so the constant-power assumption breaks.

The second version therefore fixes CdA at 1.0 m², checked two independent ways:

1. Assume each car reaches full deployment (0.95 × 750 kW) somewhere on its lap, and solve for CdA. Across the eight drivers this gives **0.97–1.11 m²**.
2. With CdA = 1.0, the final straight of every lap sits at the engine-only level. That is consistent with the car simply having no electric energy left.

Every label is recomputed at CdA = 0.9, 1.0 and 1.1 (`figures/monza_cda_sensitivity.csv`). The grid below marks with * any label that changes across that range.

![Label grid](figures/monza_label_grid.png)

![Piastri lap](figures/monza_pia_lap.png)

### Cleaning

- Only real car-data samples are kept, at about 3.7 Hz. The merged position samples are interpolated, so they are dropped.
- The feed sometimes reads throttle = 104 while speed freezes. Those rows, and the 1.5 s before each, are removed. This affected GAS (24 rows) and ALB (35 rows).
- The last 0.5 s of each straight is dropped, because the throttle signal lags the lift and those samples already include braking.
- The main straight crosses the start/finish line. To see it whole, the last 16 s of the previous lap are joined on. That part is the end of the out-lap, which explains its low power.
- A straight is flagged as a **tow** if the car ahead came within 100 m. RUS, GAS and ANT, which all had a car within 30 m ahead on the main straight, were the three fastest there (339–343 km/h, against 331–336 km/h for the other five). This confirms the flag matters.

## Limitations

- **Clip or super clip?** Public data can't reliably tell them apart. A change of 0.1 m² in CdA shifts the power at the end of a straight by about 40 kW at 320 km/h. At CdA = 1.0, only one straight ends clearly below engine-only, and that one had a tow. Super-clip labels only appear at the low end of the CdA range.
- **CdA is assumed.** It differs between cars, and it changes with tows and with active aero modes.
- **Assumed values:** mass, fuel, inertia factor, drivetrain efficiency and engine power (about 400 kW).
- **Circuit-specific FIA deployment limits** (250 kW zones, staged reductions) are not public, and they shape the curves.
- **Lap selection:** NOR's and ALB's fastest valid laps came from Q2 and Q1, not Q3. This covers eight drivers in one session.
- **Distance** is integrated from speed, so braking points can differ by a few tens of metres between drivers.

## Run it

```bash
pip install -r requirements.txt
python synthetic_test.py          # validation on laps with a known answer (~30 s)
python run_tracinginsights.py     # Monza results -> figures/
python fetch_tracinginsights.py   # optional: re-download the data (included in data/)
python run_session.py             # alternative route via FastF1 for any 2026 session
```

| File | What it does |
| --- | --- |
| `clipping.py` | physics, straight detection, v1 pooled fit, v2 fixed-CdA classifier |
| `synthetic_test.py` | simulates laps with known clips and scores both versions |
| `run_tracinginsights.py` | the Monza analysis and every figure in this README |
| `fetch_tracinginsights.py` | downloads the telemetry into the compact format in `data/` |
| `run_session.py` | the same analysis using FastF1 directly |
| `data/` | each driver's fastest lap, plus the end of the previous lap (speed, throttle, brake, gap to the car ahead) |

## Credits

Telemetry comes from [TracingInsights/2026](https://github.com/TracingInsights/2026) (Apache-2.0), built from the F1 live-timing feed via [FastF1](https://docs.fastf1.dev). The regulation figures come from public reporting on the 2026 technical regulations. This is an independent student project, not affiliated with Formula 1, the FIA or any team.
