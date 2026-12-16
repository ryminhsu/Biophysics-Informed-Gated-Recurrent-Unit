# Data

Records of 94 phalaris paddocks.
File names are set in `configs.py`.

**`observations.csv`**: one row per paddock and observation date, 15 days apart.

| Column | Meaning |
|---|---|
| `PADDOCK_ID`, `OBSERVATION_DATE` | keys |
| `GREEN` | green aboveground biomass (kg DM/ha), the target |
| `DAILY_RAIN`, `MAX_TEMP`, `MIN_TEMP`, `RADIATION`, `ET_TALL_CROP`, `RH_TMAX`, `RH_TMIN` | climate on the observation date |
| `15D_AVG_<variable>` | mean of each climate variable over the 15 days up to the observation date |
| `SumT` | temperature sum since 1 January |

The other columns are not used by the code.

**`daily.csv`**: daily climate per paddock, 2018-2024 (`DAILY_RAIN`, `MAX_TEMP`, `MIN_TEMP`, `RH_TMAX`, `RH_TMIN`,
`RADIATION`, `ET_TALL_CROP`), and `GREEN` on the observation dates. Input of Modvege (`baselines/modvege/`), of
Figure 2 and of Table S4 in `results.ipynb`.

**`modvege_parameters.csv`**: Modvege parameters calibrated per paddock on the training period, one row per
paddock and `YEAR` (test year of the dataset). The columns `RUEmax`, `alpha_PAR`, `T0`, `T1`, `T2`, `SLA`,
`K_DV`, `gammaGV`, `percentLAM`, `ST1`, `ST2`, `maxSEA` and `NI` start the look-up table of Bio-GRU-C (`K_DV` is
`K` and `gammaGV` is `gamma` in the code).

**`modvege_variables.csv`**: `GRO`, `PGRO`, `SEN`, `GV_AGE`, `ENV` per paddock, `YEAR` (test year of the dataset)
and observation date, from the Modvege run that is re-initialised with GREEN at every observation date. The
values of a date use GREEN up to the previous observation. Inputs of GC-LSTM.

**`modvege_agb.csv`**: 15-day Modvege forecasts per paddock and observation date; columns `D1`, `D2`, `D3` hold
the forecasts with the parameters calibrated on the training period of that dataset (empty after its test year).
The Modvege row of the comparison tables and the Modvege curves are computed from this file.

**`paddock_farm.csv`**: `PADDOCK_ID`, `FARM_ID`. Used by `run_bootstrap.py`.

**`farm_postcode.csv`**: `STATE`, `FARM_ID`, `POSTCODE` of every farm in NSW (27), Victoria (52) and Tasmania (3).
With the postal area boundaries of the Australian Bureau of Statistics (ASGS Edition 3, `POA_2021_AUST_GDA2020`),
it gives the map of Figure 1. No coordinates of farms or paddocks are included.

**`transfer_paddocks.csv`**: 15-day records of the paddocks in Victoria (96) and Tasmania (13) of the generalisation
experiment (`run_transfer.py`), in the columns of `observations.csv` plus `STATE` and `FARM_ID`.

**`transfer_daily.csv`**: daily climate of these paddocks, 2018-2024, in the columns of `daily.csv`. Input of Table S4 in
`results.ipynb`.

Radiation is converted to photosynthetically active radiation (factor 0.45) when the data are loaded.
