"""Train a toy 3-feature logistic-regression model and register it with ModelPilot.

The joblib dump is intercepted by ModelPilot's auto-logging, so the model artifact
is uploaded and registered on the ModelPilot Server automatically.
"""
from joblib import dump
from sklearn.datasets import make_blobs
from sklearn.linear_model import LogisticRegression

from modelpilot import Task

task = Task.init(project_name="serving examples", task_name="custom train model", output_uri=True)

# synthetic 3-D binary classification data
features, labels = make_blobs(n_samples=100, centers=2, n_features=3, random_state=1)

# fit the model on the full dataset
classifier = LogisticRegression()
classifier.fit(features, labels)

dump(classifier, filename="custom-model.pkl", compress=9)
