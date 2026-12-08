"""Classical machine learning baselines. They are fitted on the flattened input window."""
from sklearn.ensemble import BaggingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

NAMES = ('Linear Regression', 'Random Forest', 'XGBoost', 'Bootstrapped Bagging')


def build(name, cfg):
    """Regressor `name` with the settings selected for dataset `cfg`."""
    if name == 'Linear Regression':
        return LinearRegression()
    if name == 'Random Forest':
        return RandomForestRegressor(**cfg['rf'])
    if name == 'XGBoost':
        return XGBRegressor(**cfg['xgb'])
    if name == 'Bootstrapped Bagging':
        kw = dict(cfg['bagging'])
        return BaggingRegressor(estimator=DecisionTreeRegressor(**kw.pop('tree')), **kw)
    raise ValueError(name)
