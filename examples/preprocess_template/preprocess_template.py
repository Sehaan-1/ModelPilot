"""Preprocess class template for ModelPilot endpoints.

Copy this file as the starting point for your own endpoint. The class must be named
``Preprocess``; everything else is optional — no base class to inherit from, and you
only implement the hooks you need.
"""
from typing import Any, Optional, Callable, Union


# The class must be named exactly "Preprocess"
# No need to inherit or to implement all methods
class Preprocess(object):
    """
    The class must be named "Preprocess". Beyond that there are no constraints:
    no inheritance, and every hook is optional.

    Notice! Instances are not thread-confined: the same instance may be accessed from
    multiple threads simultaneously. To keep per-request data safe, stash it in the
    `state` dict argument of the preprocess/process/postprocess functions.

    The default execution flow is synchronous:

    1. RestAPI(...) -> body: Union[bytes, dict]
    2. preprocess(body: Union[bytes, dict], ...) -> data: Any
    3. process(data: Any, ...) -> data: Any
    4. postprocess(data: Any, ...) -> result: dict
    5. RestAPI(result: dict) -> response payload
    """

    def __init__(self):
        # one-time worker state (never per request);
        # the inference service also sets self.model_endpoint to reference the
        # served endpoint object
        self.model_endpoint = None  # type: modelpilot.serving.endpoints.ModelEndpoint

    def load(self, local_file_name: str) -> Any:  # noqa
        """
        Optional: custom model-loading hook, handy when the inference engine needs
        the model loaded in a particular way.

        Notice! With the specific engines (i.e. not Custom), the returned object is
        handed to the inference engine as-is, so it must not be None — otherwise the
        endpoint is ignored!

        :param local_file_name: local file path to load the model from

        :return: object the engine will call .predict() on for inference.
        """
        pass

    def preprocess(
            self,
            body: Union[bytes, dict],
            state: dict,
            collect_custom_statistics_fn: Optional[Callable[[dict], None]],
    ) -> Any:  # noqa
        """
        Optional: reshape the request payload; any return type is allowed.
        The returned object is passed as-is to the inference stage.

        :param body: dictionary or bytes as received from the RestAPI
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
        return body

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
        return data

    def postprocess(
            self,
            data: Any,
            state: dict,
            collect_custom_statistics_fn: Optional[Callable[[dict], None]],
    ) -> dict:  # noqa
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
        return data

    def send_request(  # noqa
            self,
            endpoint: str,
            version: Optional[str] = None,
            data: Optional[dict] = None
    ) -> Optional[dict]:
        """
        NOTICE: this method is replaced at runtime by the inference service.

        Helper for sending model inference requests back into the serving service —
        designed for model ensembles, model pipelines, and similar compositions.
        Returns None on request error, otherwise the response data dictionary.

        Usage example:

        >>> x0, x1 = 1, 2
        >>> result = self.send_request(endpoint="test_model_sklearn", version="1", data={"x0": x0, "x1": x1})
        >>> y = result["y"]
        """
        pass
