"""XGBoost preprocessing module for ModelPilot."""
from typing import Any

import numpy as np
import xgboost as xgb


# Notice: the class must be named exactly "Preprocess"
class Preprocess(object):
    def __init__(self):
        # one-time worker state (never per request)
        pass

    def preprocess(self, body: dict, state: dict, collect_custom_statistics_fn=None) -> Any:
        # the request payload is expected to carry four numeric features: x0, x1, x2, x3
        feature_row = [body.get("x0"), body.get("x1"), body.get("x2"), body.get("x3")]
        return xgb.DMatrix([feature_row])

    def postprocess(self, data: Any, state: dict, collect_custom_statistics_fn=None) -> dict:
        # shape the inference engine's return value into the REST response:
        # model.predict's output is returned under the "y" key
        if isinstance(data, np.ndarray):
            data = data.tolist()
        return {"y": data}
