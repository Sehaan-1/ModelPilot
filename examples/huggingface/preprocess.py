"""Hugging Face preprocessing module for ModelPilot (tokenizer stage for Triton)."""
from typing import Any

from transformers import AutoTokenizer, PreTrainedTokenizer, TensorType


# Notice: the class must be named exactly "Preprocess"
class Preprocess:
    """Instantiated once per worker by the ModelPilot inference service; wraps every request."""

    def __init__(self):
        """One-time worker state (never per request)."""
        self.tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained("philschmid/MiniLM-L6-H384-uncased-sst2")

    def preprocess(self, body: dict, state: dict, collect_custom_statistics_fn=None) -> Any:
        """Runs when a request arrives at the ModelPilot inference service."""
        encoded = self.tokenizer(
            text=body['text'],
            max_length=16,
            truncation=True,
            return_tensors=TensorType.NUMPY,
        )

        return [
            encoded["input_ids"].tolist(),
            encoded["token_type_ids"].tolist(),
            encoded["attention_mask"].tolist(),
        ]

    def postprocess(self, data: Any, state: dict, collect_custom_statistics_fn=None) -> dict:
        """Runs when a response comes back from the Triton engine."""
        # shape the inference engine's return value into the REST response
        return {'data': data.tolist()}
