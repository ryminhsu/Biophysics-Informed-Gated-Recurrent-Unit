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

    biogru/                    the proposed model: equations in the loss, Bio-GRU with its look-up table, the loss
    baselines/                 GC-LSTM, RNN-TCN, 1D-CNN, BI-LSTM, Linear Regression, Random Forest, XGBoost,
                               Bootstrapped Bagging, ARIMA / ARIMAX, Modvege (model, calibration, export)
    pipeline/                  shared by all models: data loading and scaling, training loop, repeated runs
    configs.py                 periods and selected settings of D1, D2, D3 (Tables 4, 5 and A.14)
    search_spaces.json         search spaces of the models tuned by tune.py (Bio-GRU: Table A.14)
    tune.py                    hyperparameter selection on the validation year
    run_comparison.py          Bio-GRU against the baselines (Tables 6-8)
    run_arimax.py              ARIMA and ARIMAX (rows of Tables 6-8)
    run_bootstrap.py           paired bootstrap across paddocks, Bio-GRU against each baseline (Figure 5, Table S6)
    run_forecasts.py           forecasts for the temporal curves (Figures 6-8)
    run_ablation.py            ablation of Bio-GRU components (Tables 9-11)
    run_sensitivity.py         sensitivity to hyperparameters and starting values (Figure 9, Tables S2 and S3)
    run_scalability.py         tuning time for 15 to 94 paddocks (Figure 10)
    run_holdout.py             paddocks held out of training, 5 folds grouped by farm (Figure 11, Table S4)
    run_alpha_curve.py         validation and test R2 against the loss weight alpha (Figure B.12, Table S5)
    plots.py                   figures of the paper
    results.ipynb              tables and figures of the paper in their order, read from results/
    data/                      paddock data (see data/README.md)
    results/                   output of the scripts; results/tuning/ holds every trial of every search

## Notation

Names in the code follow the paper. Look-up table parameters are named by the subscript of $\theta$
(`NI`, `RUEmax`, `SLA`, `percentLAM`, `alpha_PAR`, `T0`, `T1`, `T2`, `ST1`, `ST2`, `maxSEA`, `K`, `gamma`, `W`, `AGE`;
`minSEA = 2 - maxSEA`). `beta` is the growth modifier, `alpha` the weight of `L_match`, `eta` and `eta_bio` the
learning rates of the network and of the look-up table, and `lookback` the number of 15-day steps in the input window.

## Setup

    pip install -r requirements.txt

Python 3.12, PyTorch 2.11.0, scikit-learn 1.8.0, XGBoost 3.0.3, Optuna 4.8.0, statsmodels 0.15.0.
Run all commands from the root of the repository.

## Data

`data/` holds the records of the 94 paddocks (anonymised paddock and farm identifiers, no coordinates).
Three datasets share the paddocks and differ in their periods:

| Dataset | Train | Validation | Test |
|---|---|---|---|
| D1 | 2018-2020 | 2021 | 2022 |
| D2 | 2018-2021 | 2022 | 2023 |
| D3 | 2018-2022 | 2023 | 2024 |

## Running

    python tune.py --dataset D3 --model "Bio-GRU"   # hyperparameter search on the validation year
    python run_comparison.py --dataset D3
    python run_arimax.py --dataset D3      # after run_comparison.py
    python run_bootstrap.py --dataset D3   # after run_comparison.py and run_arimax.py
    python run_forecasts.py --dataset D3   # after run_comparison.py and run_arimax.py
    python run_ablation.py --dataset D3
    python run_sensitivity.py --dataset D3
    python run_scalability.py
    python run_holdout.py --dataset D3
    python run_alpha_curve.py --dataset D2

Each script writes a CSV to `results/`; `results.ipynb` shows them in the order of the paper
(`jupyter nbconvert --to notebook --execute results.ipynb`). Every model is trained 10 times (run k uses seed
42 + k for all models) and tables give the mean ± SD over the runs. The weights of the epoch with the lowest
validation loss are kept, and the test year is scored once after training.

## Modvege

Modvege is calibrated per paddock on the training period of each dataset and then used as a 15-day forecaster.

    python -m baselines.modvege.calibrate D1 --max-trials 1200
    python -m baselines.modvege.calibrate D2 --max-trials 1200
    python -m baselines.modvege.calibrate D3                      # 3,600 trials per paddock, for Table 12
    python -m baselines.modvege.export

`baselines.modvege.export` writes the Modvege forecasts, variables and parameters that the other scripts read.
