# Bio-GRU

Code and data for "Biophysics-Informed Neural Network for Learning Short-Term Dynamics of Pasture Aboveground
Biomass Under Climatic Drivers".

Bio-GRU forecasts green pasture biomass 15 days ahead for each paddock. A two-layer GRU is trained with a
loss that adds the growth and senescence equations of the green vegetative compartment of Modvege
(Jouven et al., 2006). The parameters of these equations are stored per paddock in a trainable look-up
table and estimated by backpropagation together with the network. At forecast time only the GRU is used.

    L = L_data + L_biop + alpha * L_match

- `L_data`: GRU forecast against the observed value
- `L_biop`: forecast of the equations against the observed value (updates the look-up table)
- `L_match`: GRU forecast against the forecast of the equations (updates the GRU)

## Layout

The proposed model, the baselines and the code shared by all models are separate packages; the scripts at the
top level produce the tables and figures.

    biogru/                    the proposed model
        equations.py           Modvege equations embedded in the loss (LAI, light, temperature and seasonal factors)
        models.py              Bio-GRU with its look-up table, the plain GRU, bounds of the look-up table parameters
                               (Table A.13)
        loss.py                the loss above
    baselines/
        deep.py                GC-LSTM, RNN-TCN, 1D-CNN, BI-LSTM
        classical.py           Linear Regression, Random Forest, XGBoost, Bootstrapped Bagging
        arima.py               ARIMA and ARIMAX, one model per paddock
        modvege/model.py       Modvege (daily simulation of the biomass compartments)
        modvege/simulate.py    continuous simulation and 15-day forecasts for one paddock
        modvege/calibrate.py   per-paddock calibration on the training period (Table 12)
        modvege/export.py      Modvege forecasts, variables and parameters used by the other scripts
    pipeline/                  shared by all models
        data.py                loading, paddock-wise scaling, windows
        train.py               training loop, metrics
        experiment.py          repeated runs of one model on one dataset
    configs.py                 periods and selected settings of D1, D2, D3 (Tables 4, 5 and A.14)
    search_spaces.json         search spaces of the models tuned by tune.py (Bio-GRU: Table A.14)
    tune.py                    hyperparameter selection on the validation year
    run_comparison.py          Bio-GRU against the baselines (Tables 6-8)
    run_arimax.py              ARIMA and ARIMAX (rows of Tables 6-8)
    run_bootstrap.py           paired bootstrap across paddocks for the difference in R2 between Bio-GRU and
                               each baseline (Figure 5, Table S6)
    run_forecasts.py           forecasts for the temporal curves (Figures 6-8)
    run_ablation.py            ablation of Bio-GRU components (Tables 9-11)
    run_sensitivity.py         sensitivity to hyperparameters and to the look-up table starting values (Figure 9,
                               Tables S2 and S3 of the Supplementary Material)
    run_scalability.py         tuning time for 15 to 94 paddocks (Figure 10)
    run_holdout.py             forecasts for paddocks held out of training, 5 folds grouped by farm (Figure 11,
                               Table S4): Bio-GRU, the baselines trained across paddocks, and the GRU-only
                               ablation variant
    run_alpha_curve.py         validation and test R2 against the loss weight alpha (Figure B.12, Table S5)
    plots.py                   figures of the paper, in their order (Figure 2 is a diagram)
    results.ipynb              tables and figures of the paper in their order, then other results; read from results/
    data/                      paddock data (see data/README.md)
    results/                   output of the scripts; results/tuning/ holds every trial of every search

## Notation

Names in the code follow the paper. Look-up table parameters are named by the subscript of $\theta$.

| Paper | Code | Meaning |
|---|---|---|
| $\theta_{\mathrm{NI}}$ | `NI` | nitrogen nutrition index |
| $\theta_{\mathrm{RUE_{max}}}$ | `RUEmax` | maximum radiation use efficiency |
| $\theta_{\mathrm{SLA}}$ | `SLA` | specific leaf area |
| $\theta_{\\%\mathrm{LAM}}$ | `percentLAM` | percentage of laminae |
| $\theta_{\alpha_{\mathrm{PAR}}}$ | `alpha_PAR` | light interception coefficient |
| $\theta_{T_0}$, $\theta_{T_1}$, $\theta_{T_2}$ | `T0`, `T1`, `T2` | threshold temperatures |
| $\theta_{\mathrm{ST_1}}$, $\theta_{\mathrm{ST_2}}$ | `ST1`, `ST2` | thermal time thresholds of the seasonal effect |
| $\theta_{\mathrm{maxSEA}}$, $\theta_{\mathrm{minSEA}}$ | `maxSEA`, `minSEA` | seasonal effect bounds; `minSEA = 2 - maxSEA` |
| $\theta_{K}$ | `K` | basic senescence rate |
| $\theta_{\gamma}$ | `gamma` | respiration loss fraction during senescence |
| $\theta_{W}$ | `W` | scalar in place of $f(W)$ |
| $\theta_{\mathrm{AGE}}$ | `AGE` | scalar in place of $f(\mathrm{AGE})$ |
| $\beta$ | `beta` | growth modifier |
| $\alpha$ | `alpha` | weight of `L_match` |
| $\eta$ | `eta` | learning rate of the network |
| $\eta_{\mathrm{bio}}$ | `eta_bio` | learning rate of the look-up table |
| $W$ (window length) | `lookback` | number of 15-day steps in the input window |

## Setup

    pip install -r requirements.txt

`requirements.txt` pins the versions used for the files in `results/` (Python 3.12, PyTorch 2.11.0,
scikit-learn 1.8.0, XGBoost 3.0.3, Optuna 4.8.0, statsmodels 0.15.0; macOS, CPU). The scripts also run with
newer versions (tested with PyTorch 2.15, NumPy 2.5 and pandas 3.1); the results of Bio-GRU are then the same and
those of RNN-TCN, 1D-CNN, Random Forest and XGBoost differ slightly (R² by less than 0.01).
Run all commands from the root of the repository.

## Data

`data/` holds the records of the 94 paddocks (anonymised paddock and farm identifiers, no coordinates).
Three datasets share the paddocks and differ in their periods:

| Dataset | Train | Validation | Test |
|---|---|---|---|
| D1 | 2018-2020 | 2021 | 2022 |
| D2 | 2018-2021 | 2022 | 2023 |
| D3 | 2018-2022 | 2023 | 2024 |

## Hyperparameter selection

`tune.py` applies one rule to Bio-GRU and to every tuned baseline, using the validation year only:

1. 120 Optuna (TPE, seed 42) trials; each trial trains one run (seed 42) and is scored by validation R².
2. The five best settings are re-run with seeds 42-51 and the setting with the highest mean validation R²
   is selected. These ten runs are the model that is reported.

The window length and the learning rate are fixed per dataset for all models. `results/tuning/` keeps every
trial, the five candidates and the selected setting of each search; `configs.py` holds the selected settings.
Bio-GRU-C is Bio-GRU with the look-up table started from the per-paddock Modvege calibration; all other
settings are those of Bio-GRU. `baselines/arima.py` selects the order of ARIMA and ARIMAX with the same 120 trials
(step 2 is not needed for a deterministic model).

`search_spaces.json` holds the search spaces of the models tuned by `tune.py`. The ranges of the order of ARIMA
and ARIMAX (p and q from 0 to 5, d from 0 to 1) are set in `baselines/arima.py`, and the calibration ranges of
Modvege in `baselines/modvege/calibrate.py`.

    python tune.py --dataset D3 --model "Bio-GRU"

## Running

    python run_comparison.py --dataset D3
    python run_arimax.py --dataset D3      # after run_comparison.py
    python run_bootstrap.py --dataset D3   # after run_comparison.py and run_arimax.py
    python run_forecasts.py --dataset D3   # after run_comparison.py and run_arimax.py
    python run_ablation.py --dataset D3
    python run_sensitivity.py --dataset D3
    python run_scalability.py
    python run_holdout.py --dataset D3
    python run_alpha_curve.py --dataset D2

Each script writes a CSV to `results/`; `results.ipynb` shows them table by table and figure by figure, in the
order of the paper (`jupyter nbconvert --to notebook --execute results.ipynb`). Tables 2 and 5 and Figures 1, 3
and 4 are computed in the notebook from `data/` and `configs.py`. Every model is
trained 10 times and tables give the mean ± SD over the runs. Run k uses seed 42 + k for all models, so
runs are paired across models. Scalers are fitted on the training period, the weights of the epoch with
the lowest validation loss are kept, and the test year is scored once after training.

## Modvege

Modvege is calibrated for each paddock on the training period of a dataset (Optuna, TPE, seed 42; objective:
R² between the simulated biomass of the green vegetative compartment and GREEN). The calibrated parameters are
then fixed and the model is run as a 15-day forecaster: at every observation date the simulated green
vegetative biomass is replaced by the observed GREEN and the model runs to the next observation date with
the observed daily weather.

    python -m baselines.modvege.calibrate D1 --max-trials 1200
    python -m baselines.modvege.calibrate D2 --max-trials 1200
    python -m baselines.modvege.calibrate D3                      # 3,600 trials per paddock, for Table 12
    python -m baselines.modvege.export

The 1,200-trial calibration is used for all three datasets: it has the highest validation R² on D3. On D3 the
search runs to 3,600 trials and records the best parameters after 170, 1,200, 2,400 and 3,600 trials, which gives
the comparison of calibration budgets in Table 12; the record at 1,200 trials is the same as in a search that
stops there. `results/modvege_calibration_<dataset>.csv` holds the calibrated parameters and the calibration
time per paddock and number of trials (the files of D1 and D2 also hold a record at 2,400 trials, which is not
used). `baselines.modvege.export` writes the Modvege files in `data/` and `results/modvege_budgets_D3.csv` (Table 12).
The Modvege row of Tables 6-8, the inputs of GC-LSTM and the starting values of Bio-GRU-C come from these files.
At 1,200 trials, calibrating one dataset takes 5 to 7 hours of computation (about 1 hour with 8 paddocks in
parallel); the 3,600 trials of D3 take about 27 hours (3 to 4 hours in parallel).
