"""Multi-model pipeline preprocessing module for ModelPilot (async fan-out).

Register this endpoint with ``--engine custom_async``.
"""
from typing import Any, List


# Notice: the class must be named exactly "Preprocess"
class Preprocess(object):
    def __init__(self):
        pass

    async def preprocess(self, body: dict, state: dict, collect_custom_statistics_fn=None) -> Any:
        # no request reshaping needed; forward the payload untouched
        return body

    async def process(self, data: Any, state: dict, collect_custom_statistics_fn=None) -> Any:
        """
        Fan the request out to both pipeline stages concurrently and collect their outputs.
        The returned object is passed as-is to the postprocess function.
        """
        pending_a = self.send_request(endpoint="/test_model_sklearn_a/", version=None, data=data)
        pending_b = self.send_request(endpoint="/test_model_sklearn_b/", version=None, data=data)

        result_a = await pending_a
        result_b = await pending_b

        if not result_b or not result_a:
            raise ValueError("Error requesting inference endpoint test_model_sklearn a/b")

        return [result_a, result_b]

    async def postprocess(self, data: List[dict], state: dict, collect_custom_statistics_fn=None) -> dict:
        # combine the two stage outputs into a single averaged score
        # (assumes data is a list of at least two result dicts)
        return {"y": 0.5 * data[0]['y'][0] + 0.5 * data[1]['y'][0]}

    async def send_request(self, endpoint, version, data) -> List[dict]:
        # Mock function! Replaced by the real send_request implementation
        # when the class is constructed by the inference service
        pass
