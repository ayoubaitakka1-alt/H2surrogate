# Data

| File | Content |
|---|---|
| `train_table.csv` | the 4410 training fills of H2FillS: 2 tanks x 7 ambient (-10..50 degC) x 7 soak (-10..50 degC) x 9 delivery (-40..40 degC) x 5 ramp rates (10, 14, 18, 22, 26 MPa/min) |
| `test_setA_table.csv` | independent test set A: 1134 fills (ambient 20-50 step 5, 9 delivery temperatures, ramp 10-26 step 2), soak 25 degC |
| `val_table.csv` | independent test set B: 223 fills with off-grid ambient 22-52 degC, delivery -35, 0, 22, 35 degC, ramp 11, 16, 21, 26 MPa/min, soak 25 degC |
| `confirmation_table.csv` | independent test set C: 16 Type 3 fills with all inputs off-grid, soak 25 degC |
| `verification_V01_V14.csv`, `verification_runs/V*.xlsx` | the 14 surrogate-selected set-points re-simulated in H2FillS (Table 12 of the paper: S2 set-points, S2 with a hot soak, S2-25 on a 45 degC tank) |
| `setpoint_verification_runs.csv`, `verification_results.csv`, `verification_runs/SP*.xlsx` | the six earlier set-point runs (tank at 25 degC) |
| `raw/training_4410/` | the original H2FillS result files of the 4410 training fills, one zip per tank type and delivery temperature (245 runs each); the `T3_*` archives contain an inner folder that is named `T4_dlv*` (naming only, the data are Type 3) |
| `raw/` | the result files of the independent tests (sets A, B, C) |
| `climate/*.csv.gz` | hourly 2 m air temperature 2005-2024 (ERA5 via Open-Meteo, CC BY 4.0; Zippenfenig, Open-Meteo.com, doi:10.5281/zenodo.7970649; Hersbach et al. 2020, doi:10.1002/qj.3803), local time |

The three test sets together are the 1373 independent runs of the paper (702 exceed 85 degC). All tables are produced from the raw files by
`paper_scripts/build_tables.py`.

Table columns: `tank` (3 or 4), `T_amb`, `T_soak` (tank temperature at the start of the fill), `T_pre` (delivery temperature, degC), `rate` (MPa/min),
`T_end`, `SOC_end`, `P_end`, `t_end` (end of fill), `T_peak` (peak bulk gas temperature), `TL_peak` (peak liner temperature), `monotone`, `m_H2` (kg),
`Q_pre` (kJ), `crossed` (1 if the gas reached 85 degC before the end), `t85`, `SOC_safe`, `P_safe` (SOC and pressure at the first crossing of 85 degC, or the end state if it never crosses).
H2FillS settings: Cv equation "H2FillS Original", initial tank pressure 2 MPa, terminating pressure 70 MPa.
