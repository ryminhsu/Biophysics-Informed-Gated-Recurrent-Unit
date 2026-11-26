# Data

Place the CSV files here (names are set in `configs.py`).

**Observations** (`observations`): one row per paddock and observation date, 15 days apart.

| Column | Meaning |
|---|---|
| `PADDOCK_ID`, `OBSERVATION_DATE` | keys |
| `GREEN` | green standing biomass (kg DM/ha), the target |
| `DAILY_RAIN`, `MAX_TEMP`, `MIN_TEMP`, `RADIATION`, `ET_TALL_CROP`, `RH_TMAX`, `RH_TMIN` | climate on the observation date |
| `15D_AVG_<variable>` | mean of each climate variable over the 15 days up to the observation date |
| `SumT` | temperature sum since 1 January |

**ModVege parameters** (`modvege_params`): one row per paddock and `YEAR` (test year of the dataset) with
the calibrated values of `RUEmax`, `alpha_PAR`, `T0`, `T1`, `T2`, `SLA`, `K_DV`, `gammaGV`, `percentLAM`,
`ST1`, `ST2`, `minSEA`, `maxSEA`, `NI`, `WHC`, `WR`. Used to start the look-up table of Bio-GRU-C.

**ModVege variables** (`modvege_vars`): `GRO`, `PGRO`, `SEN`, `GV_AGE`, `ENV` per paddock and observation
date, simulated with the calibrated ModVege. Used as inputs of GC-LSTM.

**Farms** (`farms`): `PADDOCK_ID`, `FARM_ID`. Only used by `run_holdout.py`, which keeps the paddocks of one
farm in the same fold.

Radiation is converted to photosynthetically active radiation (factor 0.45) when the data are loaded.
