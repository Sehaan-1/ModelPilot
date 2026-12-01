"""Ensemble preprocessing module for ModelPilot (input/output shaping only)."""
from typing import Any

import numpy as np


# Notice: the class must be named exactly "Preprocess"
class Preprocess(object):
    def __init__(self):
        # one-time worker state (never per request)
        pass

    def preprocess(self, body: dict, state: dict, collect_custom_statistics_fn=None) -> Any:
        # the request payload is expected to carry the two features x0 and x1
        return [[body.get("x0"), body.get("x1")]]

    def postprocess(self, data: Any, state: dict, collect_custom_statistics_fn=None) -> dict:
        # shape the inference engine's return value into the REST response:
        # model.predict's output is returned under the "y" key
        if isinstance(data, np.ndarray):
            data = data.tolist()
        return {"y": data}
