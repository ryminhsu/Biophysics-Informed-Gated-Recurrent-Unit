"""Settings of the three datasets (D1-D3).

Each dataset extends the training period by one year and moves validation and test forward:
D1 tests on 2022, D2 on 2023, D3 on 2024. Periods are ((year, month), (year, month)), both ends included.
"""

DATA_DIR = 'data'
FILES = {
    'observations': 'nrm1010_phalaris_20122025.csv',
    'modvege_params': 'calibrated_biophyscial_properties(phalaris with GREEN)_15D_Cross.csv',
    'modvege_vars': 'paddock_biophysical_variables_2024 (All).csv',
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
    'lr': 0.004,
    'biogru': {'hidden_size': 16, 'dropout': 0.1, 'alpha': 1.0, 'lr_bio': 0.005},
    # starting values of the look-up table, shared by all paddocks
    'init': {'RUEmax': 2.6, 'alpha_PAR': 0.045, 'T0': 4.8, 'T1': 14.4, 'T2': 24.0, 'SLA': 0.025, 'K_DV': 0.0016,
             'gammaGV': 0.4, 'percentLAM': 0.68, 'ST1': 700, 'ST2': 1350, 'maxSEA': 1.3, 'NI': 1.0,
             'age': 1.1, 'wr': 0.6, 'gt': 0.51},
    # Bio-GRU-C: look-up table started from the per-paddock ModVege calibration
    'biogru_c': {'alpha': 1.0, 'lr_bio': 0.015, 'init': {'age': 1.1, 'wr': 0.72, 'gt': 0.52}},
    'bilstm': {'hidden_size_1': 32, 'dropout_rate': 0.11},
    'gc_lstm': {'init_w': 0.8, 'climate_encoder_size': 20, 'bio_encoder_size': 8, 'embed_dim': 24,
                'fc_hidden_size': 12, 'dropout_rate': 0.05},
    'cnn': {'out_channels_1': 16, 'out_channels_2': 48, 'out_channels_3': 40, 'kernel_size': 2,
            'fc_hidden_size': 20, 'dropout_rate': 0.1},
    'rnn_tcn': {'lstm_hidden': 24, 'tcn_channels': [32, 32], 'kernel_size': 2, 'fc_hidden': 12, 'dropout': 0.05},
    'xgb': {'n_estimators': 800, 'learning_rate': 0.046, 'max_depth': 4, 'subsample': 0.5,
            'colsample_bytree': 1.0, 'reg_alpha': 0.0051, 'reg_lambda': 1.0},
    'rf': {'n_estimators': 700, 'max_depth': 13, 'min_samples_split': 4, 'min_samples_leaf': 2,
           'max_features': 'sqrt'},
    'bagging': {'tree': {'max_depth': 8, 'min_samples_split': 9, 'min_samples_leaf': 8, 'random_state': 42},
                'n_estimators': 50, 'max_samples': 0.5, 'max_features': 0.9},
}

D2 = {
    'name': 'D2',
    'train': ((2018, 1), (2021, 12)), 'val': ((2022, 1), (2022, 12)), 'test': ((2023, 1), (2023, 12)),
    'lookback': 10,
    'lr': 0.01,
    'biogru': {'hidden_size': 26, 'dropout': 0.11, 'alpha': 0.4, 'lr_bio': 0.02},
    'init': {'RUEmax': 2.85, 'alpha_PAR': 0.045, 'T0': 4.7, 'T1': 14.4, 'T2': 27.7, 'SLA': 0.033, 'K_DV': 0.0011,
             'gammaGV': 0.42, 'percentLAM': 0.75, 'ST1': 700, 'ST2': 1620, 'maxSEA': 1.3, 'NI': 1.03,
             'age': 1.09, 'wr': 0.68, 'gt': 1.49},
    'biogru_c': {'alpha': 0.4, 'lr_bio': 0.012, 'init': {'age': 1.8, 'wr': 0.5, 'gt': 0.8}},
    'bilstm': {'hidden_size_1': 12, 'dropout_rate': 0.07},
    'gc_lstm': {'init_w': 0.95, 'climate_encoder_size': 24, 'bio_encoder_size': 4, 'embed_dim': 24,
                'fc_hidden_size': 12, 'dropout_rate': 0.09},
    'cnn': {'out_channels_1': 18, 'out_channels_2': 16, 'out_channels_3': 56, 'kernel_size': 3,
            'fc_hidden_size': 24, 'dropout_rate': 0.05},
    'rnn_tcn': {'lstm_hidden': 32, 'tcn_channels': [28, 28], 'kernel_size': 3, 'fc_hidden': 24, 'dropout': 0.18},
    'xgb': {'n_estimators': 750, 'learning_rate': 0.056, 'max_depth': 3, 'subsample': 0.9,
            'colsample_bytree': 0.8, 'reg_alpha': 0.6, 'reg_lambda': 37.0},
    'rf': {'n_estimators': 150, 'max_depth': 12, 'min_samples_split': 9, 'min_samples_leaf': 6,
           'max_features': 'sqrt'},
    'bagging': {'tree': {'max_depth': 11, 'min_samples_split': 15, 'min_samples_leaf': 8},
                'n_estimators': 200, 'max_samples': 0.7, 'max_features': 0.9},
}

D3 = {
    'name': 'D3',
    'train': ((2018, 1), (2022, 12)), 'val': ((2023, 1), (2023, 12)), 'test': ((2024, 1), (2024, 12)),
    'lookback': 4,
    'lr': 0.006,
    'biogru': {'hidden_size': 28, 'dropout': 0.1, 'alpha': 0.6, 'lr_bio': 0.005},
    'init': {'RUEmax': 2.7, 'alpha_PAR': 0.045, 'T0': 4.0, 'T1': 12.0, 'T2': 20.0, 'SLA': 0.03, 'K_DV': 0.0029,
             'gammaGV': 0.4, 'percentLAM': 0.68, 'ST1': 700, 'ST2': 1620, 'maxSEA': 1.3, 'NI': 0.9,
             'age': 1.32, 'wr': 0.16, 'gt': 1.44},
    'biogru_c': {'alpha': 0.6, 'lr_bio': 0.005, 'init': {'age': 2.88, 'wr': 0.27, 'gt': 0.9}},
    'bilstm': {'hidden_size_1': 44, 'dropout_rate': 0.15},
    'gc_lstm': {'init_w': 0.4, 'climate_encoder_size': 28, 'bio_encoder_size': 4, 'embed_dim': 20,
                'fc_hidden_size': 12, 'dropout_rate': 0.05},
    'cnn': {'out_channels_1': 18, 'out_channels_2': 20, 'out_channels_3': 52, 'kernel_size': 3,
            'fc_hidden_size': 28, 'dropout_rate': 0.1},
    'rnn_tcn': {'lstm_hidden': 12, 'tcn_channels': [16, 16], 'kernel_size': 2, 'fc_hidden': 16, 'dropout': 0.1},
    'xgb': {'n_estimators': 800, 'learning_rate': 0.04, 'max_depth': 3, 'subsample': 0.8,
            'colsample_bytree': 1.0, 'reg_alpha': 3.9, 'reg_lambda': 1.0},
    'rf': {'n_estimators': 750, 'max_depth': 13, 'min_samples_split': 11, 'min_samples_leaf': 2,
           'max_features': 'sqrt'},
    'bagging': {'tree': {'max_depth': 12, 'min_samples_split': 4, 'min_samples_leaf': 6, 'random_state': 42},
                'n_estimators': 50, 'max_samples': 0.5, 'max_features': 0.9, 'random_state': 42},
}

DATASETS = {'D1': D1, 'D2': D2, 'D3': D3}
