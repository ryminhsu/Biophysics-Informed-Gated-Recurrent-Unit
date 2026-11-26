# Bio-GRU

Code for "Biophysics-Informed Neural Network for Learning Short-Term Dynamics of Pasture Aboveground
Biomass Under Climatic Drivers".

Bio-GRU forecasts green pasture biomass 15 days ahead for each paddock. A two-layer GRU is trained with a
loss that adds the growth and senescence equations of the green vegetative compartment of ModVege
(Jouven et al., 2006). The parameters of these equations are stored per paddock in a trainable look-up
table and estimated by backpropagation together with the network. At forecast time only the GRU is used.

    L = L_data + L_biop + alpha * L_match

- `L_data`: GRU forecast against the observed value
- `L_biop`: forecast of the equations against the observed value (updates the look-up table)
- `L_match`: GRU forecast against the forecast of the equations (updates the GRU)

## Layout

    biogru/modvege.py      ModVege equations (LAI, light, temperature and seasonal factors)
    biogru/models.py       Bio-GRU, GRU, bounds of the look-up table parameters
    biogru/loss.py         the loss above
    biogru/data.py         loading, paddock-wise scaling, windows
    biogru/train.py        training loop, metrics
    biogru/baselines.py    GC-LSTM, RNN-TCN, 1D-CNN, BI-LSTM
    biogru/experiment.py   repeated runs of one model on one dataset
    configs.py             periods and settings of D1, D2, D3
    run_comparison.py      Bio-GRU against the baselines
    run_ablation.py        ablation of Bio-GRU components
    run_sensitivity.py     sensitivity to hyperparameters and to the look-up table starting values
    run_holdout.py         forecasts for paddocks left out of training (grouped k-fold over farms)
    tune.py                Optuna search on the validation period

## Setup

    pip install -r requirements.txt

Tested with Python 3.12, PyTorch 2.11, scikit-learn 1.8.0 and XGBoost 3.0.3 on macOS (CPU).

## Data

The paddock data are not part of this repository; `data/README.md` lists the files and columns the code
expects. Three datasets share the same 94 paddocks and differ in their periods:

| Dataset | Train | Validation | Test |
|---|---|---|---|
| D1 | 2018-2020 | 2021 | 2022 |
| D2 | 2018-2021 | 2022 | 2023 |
| D3 | 2018-2022 | 2023 | 2024 |

## Running

    python run_comparison.py --dataset D3
    python run_ablation.py --dataset D3
    python run_sensitivity.py --dataset D3
    python run_holdout.py --dataset D3 --scaling paddock
    python tune.py --dataset D3

Each script writes a CSV to `results/`. Every model is trained 10 times; run k uses seed 42 + k for all
models, so runs are paired across models. Scalers are fitted on the training period, the weights with the
lowest validation loss are kept, and the test period is scored once after training.

The ModVege baseline is calibrated separately and is not included in these scripts.
