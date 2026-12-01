"""Train a small voting-regressor ensemble and register it with ModelPilot.

The joblib dump is intercepted by ModelPilot's auto-logging, so the model artifact
is uploaded and registered on the ModelPilot Server automatically.
"""
from joblib import dump
from sklearn.datasets import make_blobs
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.neighbors import KNeighborsRegressor

from modelpilot import Task

task = Task.init(project_name="serving examples", task_name="train model ensemble", output_uri=True)

# synthetic 2-D regression data
features, labels = make_blobs(n_samples=100, centers=2, n_features=2, random_state=1)

knn = KNeighborsRegressor(n_neighbors=5)
knn.fit(features, labels)

rf = RandomForestRegressor(n_estimators=50)
rf.fit(features, labels)

members = [("knn", knn), ("rf", rf)]
ensemble = VotingRegressor(members)
ensemble.fit(features, labels)

dump(ensemble, filename="ensemble-vr.pkl", compress=9)
