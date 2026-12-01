"""Train a LightGBM multiclass classifier on the iris dataset and register it with ModelPilot."""
import lightgbm as lgb
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from modelpilot import Task

task = Task.init(project_name="serving examples", task_name="train lightgbm model", output_uri=True)

iris = load_iris()
labels = iris['target']
features = iris['data']
x_train, x_test, y_train, y_test = train_test_split(features, labels, test_size=0.1)
train_set = lgb.Dataset(x_train, label=y_train)

hyperparams = {
    'objective': 'multiclass',
    'metric': 'softmax',
    'num_class': 3,
}
booster = lgb.train(params=hyperparams, train_set=train_set)

booster.save_model("lgbm_model")
