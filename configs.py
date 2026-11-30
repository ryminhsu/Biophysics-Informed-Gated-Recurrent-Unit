"""Settings of the three datasets (D1-D3).

Each dataset extends the training period by one year and moves validation and test forward:
D1 tests on 2022, D2 on 2023, D3 on 2024. Periods are ((year, month), (year, month)), both ends included.
"""

DATA_DIR = 'data'
FILES = {
    'observations': 'observations.csv',
    'modvege_params': 'modvege_parameters.csv',
    'modvege_vars': 'modvege_variables.csv',
    'farms': 'paddock_farm.csv',   # PADDOCK_ID, FARM_ID; only needed by run_holdout.py
}

EPOCHS = 12
BATCH_SIZE = 128
RUNS = 10          # run k uses seed 42 + k for every model
N_PADDOCKS = 94

D1 = {
    'name': 'D1',
    'train': ((2018, 1), (2020, 12)), 'val': ((2021, 1), (2021, 12)), 'test': ((2022, 1), (2022, 12)),
    'lookback': 3,
    'eta': 0.004,
    'biogru': {'hidden_size': 24, 'dropout': 0.12, 'alpha': 0.96, 'eta_bio': 0.02},
    # starting values of the look-up table, shared by all paddocks
    'init': {'RUEmax': 3.0, 'alpha_PAR': 0.045, 'T0': 4.0, 'T1': 10.0, 'T2': 20.0, 'SLA': 0.025, 'K': 0.0011,
             'gamma': 0.4, 'percentLAM': 0.68, 'ST1': 700.0, 'ST2': 1350.0, 'maxSEA': 1.3, 'NI': 0.72,
             'AGE': 1.1, 'W': 0.8, 'beta': 1.2},
    # Bio-GRU-C: look-up table started from the per-paddock Modvege calibration
    'biogru_c': {'alpha': 1.0, 'eta_bio': 0.015, 'init': {'AGE': 1.1, 'W': 0.72, 'beta': 0.52}},
    'bilstm': {'hidden_size_1': 32, 'dropout_rate': 0.05},
    'gc_lstm': {'init_w': 0.8, 'climate_encoder_size': 20, 'bio_encoder_size': 8, 'embed_dim': 24,
                'fc_hidden_size': 12, 'dropout_rate': 0.05},
    'cnn': {'out_channels_1': 22, 'out_channels_2': 36, 'out_channels_3': 68, 'kernel_size': 2,
            'fc_hidden_size': 30, 'dropout_rate': 0.05},
    'rnn_tcn': {'lstm_hidden': 28, 'tcn_channels': [36, 36], 'kernel_size': 2, 'fc_hidden': 16,
                'dropout': 0.07},
    'xgb': {'n_estimators': 900, 'learning_rate': 0.03337, 'max_depth': 4, 'subsample': 0.7,
            'colsample_bytree': 0.8, 'reg_alpha': 0.01942, 'reg_lambda': 7.0},
    'rf': {'n_estimators': 400, 'max_depth': 14, 'min_samples_split': 3, 'min_samples_leaf': 1,
           'max_features': 'sqrt'},
    'bagging': {'tree': {'max_depth': 10, 'min_samples_split': 6, 'min_samples_leaf': 3}, 'n_estimators': 150,
                'max_samples': 0.6, 'max_features': 1.0},
}

D2 = {
    'name': 'D2',
    'train': ((2018, 1), (2021, 12)), 'val': ((2022, 1), (2022, 12)), 'test': ((2023, 1), (2023, 12)),
    'lookback': 10,
    'eta': 0.01,
    'biogru': {'hidden_size': 22, 'dropout': 0.11, 'alpha': 0.91, 'eta_bio': 0.015},
    # starting values of the look-up table, shared by all paddocks
    'init': {'RUEmax': 3.0, 'alpha_PAR': 0.045, 'T0': 4.0, 'T1': 10.0, 'T2': 20.0, 'SLA': 0.025, 'K': 0.0013,
             'gamma': 0.4, 'percentLAM': 0.68, 'ST1': 700.0, 'ST2': 1350.0, 'maxSEA': 1.3, 'NI': 0.99,
             'AGE': 1.9, 'W': 0.7, 'beta': 0.6},
    # Bio-GRU-C: look-up table started from the per-paddock Modvege calibration
    'biogru_c': {'alpha': 0.4, 'eta_bio': 0.012, 'init': {'AGE': 1.8, 'W': 0.5, 'beta': 0.8}},
    'bilstm': {'hidden_size_1': 28, 'dropout_rate': 0.19},
    'gc_lstm': {'init_w': 0.95, 'climate_encoder_size': 24, 'bio_encoder_size': 4, 'embed_dim': 24,
                'fc_hidden_size': 12, 'dropout_rate': 0.09},
    'cnn': {'out_channels_1': 20, 'out_channels_2': 40, 'out_channels_3': 52, 'kernel_size': 2,
            'fc_hidden_size': 32, 'dropout_rate': 0.05},
    'rnn_tcn': {'lstm_hidden': 32, 'tcn_channels': [16, 16], 'kernel_size': 2, 'fc_hidden': 12,
                'dropout': 0.07},
    'xgb': {'n_estimators': 500, 'learning_rate': 0.03008, 'max_depth': 2, 'subsample': 0.8,
            'colsample_bytree': 1.0, 'reg_alpha': 3.251, 'reg_lambda': 43.0},
    'rf': {'n_estimators': 150, 'max_depth': 18, 'min_samples_split': 8, 'min_samples_leaf': 4,
           'max_features': 'sqrt'},
    'bagging': {'tree': {'max_depth': 13, 'min_samples_split': 5, 'min_samples_leaf': 7}, 'n_estimators': 250,
                'max_samples': 0.8, 'max_features': 1.0},
}

D3 = {
    'name': 'D3',
    'train': ((2018, 1), (2022, 12)), 'val': ((2023, 1), (2023, 12)), 'test': ((2024, 1), (2024, 12)),
    'lookback': 4,
    'eta': 0.006,
    'biogru': {'hidden_size': 18, 'dropout': 0.08, 'alpha': 0.48, 'eta_bio': 0.009},
    # starting values of the look-up table, shared by all paddocks
    'init': {'RUEmax': 3.0, 'alpha_PAR': 0.045, 'T0': 4.0, 'T1': 10.0, 'T2': 20.0, 'SLA': 0.025, 'K': 0.0033,
             'gamma': 0.4, 'percentLAM': 0.68, 'ST1': 700.0, 'ST2': 1350.0, 'maxSEA': 1.3, 'NI': 0.48,
             'AGE': 2.7, 'W': 0.5, 'beta': 0.7},
    # Bio-GRU-C: look-up table started from the per-paddock Modvege calibration
    'biogru_c': {'alpha': 0.6, 'eta_bio': 0.005, 'init': {'AGE': 2.88, 'W': 0.27, 'beta': 0.9}},
    'bilstm': {'hidden_size_1': 44, 'dropout_rate': 0.16},
    'gc_lstm': {'init_w': 0.4, 'climate_encoder_size': 28, 'bio_encoder_size': 4, 'embed_dim': 20,
                'fc_hidden_size': 12, 'dropout_rate': 0.05},
    'cnn': {'out_channels_1': 20, 'out_channels_2': 40, 'out_channels_3': 40, 'kernel_size': 2,
            'fc_hidden_size': 24, 'dropout_rate': 0.05},
    'rnn_tcn': {'lstm_hidden': 12, 'tcn_channels': [20, 20], 'kernel_size': 3, 'fc_hidden': 28,
                'dropout': 0.13},
    'xgb': {'n_estimators': 1100, 'learning_rate': 0.04098, 'max_depth': 3, 'subsample': 0.8,
            'colsample_bytree': 0.8, 'reg_alpha': 2.072, 'reg_lambda': 25.0},
    'rf': {'n_estimators': 800, 'max_depth': 15, 'min_samples_split': 7, 'min_samples_leaf': 1,
           'max_features': 'sqrt'},
    'bagging': {'tree': {'max_depth': 13, 'min_samples_split': 9, 'min_samples_leaf': 6}, 'n_estimators': 300,
                'max_samples': 0.7, 'max_features': 1.0},
}

DATASETS = {'D1': D1, 'D2': D2, 'D3': D3}
