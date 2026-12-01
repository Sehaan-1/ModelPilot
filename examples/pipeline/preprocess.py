"""Multi-model pipeline preprocessing module for ModelPilot (synchronous fan-out)."""
from concurrent.futures import ThreadPoolExecutor
from typing import Any, List


# Notice: the class must be named exactly "Preprocess"
class Preprocess(object):
    def __init__(self):
        # one-time worker state (never per request)
        self.executor = ThreadPoolExecutor(max_workers=32)

    def process(self, data: Any, state: dict, collect_custom_statistics_fn=None) -> Any:
        """
        Fan the request out to both pipeline stages concurrently and collect their outputs.
        The returned object is passed as-is to the postprocess function.
        """
        future_a = self.executor.submit(self.send_request, endpoint="/test_model_sklearn_a/", version=None, data=data)
        future_b = self.executor.submit(self.send_request, endpoint="/test_model_sklearn_b/", version=None, data=data)

        result_a = future_a.result()
        result_b = future_b.result()

        if not result_b or not result_a:
            raise ValueError("Error requesting inference endpoint test_model_sklearn a/b")

        return [result_a, result_b]

    def postprocess(self, data: List[dict], state: dict, collect_custom_statistics_fn=None) -> dict:
        # combine the two stage outputs into a single averaged score
        # (assumes data is a list of at least two result dicts)
        return {"y": 0.5 * data[0]['y'][0] + 0.5 * data[1]['y'][0]}

    def send_request(self, endpoint, version, data) -> List[dict]:
        # Mock function! Replaced by the real send_request implementation
        # when the class is constructed by the inference service
        pass
