"""Custom preprocessing module for ModelPilot (joblib-loaded model, full hook set).

Execution flow (synchronous):

1. RestAPI(...) -> body: dict
2. preprocess(body: dict, ...) -> data: Any
3. process(data: Any, ...) -> data: Any
4. postprocess(data: Any, ...) -> result: dict
5. RestAPI(result: dict) -> response payload
"""
from typing import Any, Callable, Optional

import joblib
import numpy as np


# Notice: the class must be named exactly "Preprocess"
class Preprocess(object):
    def __init__(self):
        """
        One-time worker state goes here (usually the model object).
        These attributes are shared across threads; for per-request state use the
        `state` dict argument handed to the pre/post/process functions.
        """
        self._model = None

    def load(self, local_file_name: str) -> Optional[Any]:  # noqa
        """
        Optional: custom model-loading hook, handy when the inference engine needs
        the model loaded in a particular way.

        :param local_file_name: local file path to load the model from
        :return: object the engine will call .predict() on for inference
        """

        # load the actual model artifact
        self._model = joblib.load(local_file_name)

    def preprocess(self, body: dict, state: dict, collect_custom_statistics_fn=None) -> Any:
        """
        Optional: reshape the request payload; any return type is allowed.
        The returned object is passed as-is to the inference stage.

        :param body: dictionary as received from the RestAPI
        :param state: per-request dict for passing data to the process/postprocess calls
            (a fresh empty dict is provided for every request).
            Usage example:
            >>> def preprocess(..., state):
                    state['preprocess_aux_data'] = [1,2,3]
            >>> def postprocess(..., state):
                    print(state['preprocess_aux_data'])
        :param collect_custom_statistics_fn: optional callable for reporting a custom set of
            key/values to the statistics collector service.
            None is passed when the statistics collector is not configured, or when the current
            request is not sampled for collection.

            Usage example:
            >>> print(body)
            {"x0": 1, "x1": 2}
            >>> if collect_custom_statistics_fn:
            >>>   collect_custom_statistics_fn({"x0": 1, "x1": 2})

        :return: object passed directly to the model inference
        """

        # the feature vector arrives under the `features` entry of the request dict
        return np.array(body.get("features", []), dtype=np.float)

    def process(
            self,
            data: Any,
            state: dict,
            collect_custom_statistics_fn: Optional[Callable[[dict], None]],
    ) -> Any:  # noqa
        """
        Optional: work on the preprocessed data; any return type is allowed.
        The returned object is passed as-is to the postprocess function.

        :param data: object as returned from the preprocess function
        :param state: per-request dict for passing data to the postprocess call
            (a fresh dict instance per request).
            Usage example:
            >>> def preprocess(..., state):
                    state['preprocess_aux_data'] = [1,2,3]
            >>> def postprocess(..., state):
                    print(state['preprocess_aux_data'])
        :param collect_custom_statistics_fn: optional callable for reporting a custom set of
            key/values to the statistics collector service.
            None is passed when the statistics collector is not configured, or when the current
            request is not sampled for collection.

            Usage example:
            >>> if collect_custom_statistics_fn:
            >>>   collect_custom_statistics_fn({"type": "classification"})

        :return: object passed directly to the postprocess function
        """

        # the heavy lifting happens here: run the model.
        # `data` is a float numpy array, because that is what preprocess prepared
        predictions = self._model.predict(np.atleast_2d(data))
        # predictions is also a numpy array, as returned by the fit/predict API
        return predictions

    def postprocess(self, data: Any, state: dict, collect_custom_statistics_fn=None) -> dict:
        """
        Optional: shape the inference engine's return value into the response.
        The returned dict becomes the REST response body as-is.

        :param data: object as returned from the inference stage
        :param state: per-request dict carrying anything stored by earlier hooks
            (a fresh dict instance per request).
            Usage example:
            >>> def preprocess(..., state):
                    state['preprocess_aux_data'] = [1,2,3]
            >>> def postprocess(..., state):
                    print(state['preprocess_aux_data'])
        :param collect_custom_statistics_fn: optional callable for reporting a custom set of
            key/values to the statistics collector service.
            None is passed when the statistics collector is not configured, or when the current
            request is not sampled for collection.

            Usage example:
            >>> if collect_custom_statistics_fn:
            >>>   collect_custom_statistics_fn({"y": 1})

        :return: dictionary used directly as the RestAPI response payload
        """

        # convert the numpy predictions into a plain list for JSON serialization
        # and return it under the "predict" key
        return {"predict": data.tolist()}
