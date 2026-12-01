"""Train an XGBoost regressor on the iris dataset and register it with ModelPilot."""
import xgboost as xgb
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from modelpilot import Task

task = Task.init(project_name="serving examples", task_name="train xgboost model", output_uri=True)

features, labels = load_iris(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    features, labels, test_size=0.2, random_state=100
)

train_set = xgb.DMatrix(x_train, label=y_train)
eval_set = xgb.DMatrix(x_test, label=y_test)

hyperparams = {"objective": "reg:squarederror", "eval_metric": "rmse"}

booster = xgb.train(
    hyperparams,
    train_set,
    num_boost_round=100,
    evals=[(train_set, "train"), (eval_set, "test")],
    verbose_eval=0,
)

booster.save_model("xgb_model")
