"""PyTorch preprocessing module for ModelPilot (MNIST digit images)."""
import io
from typing import Any, Union

import numpy as np
from PIL import Image, ImageOps

from modelpilot import StorageManager


# Notice: the class must be named exactly "Preprocess"
class Preprocess(object):
    def __init__(self):
        # one-time worker state (never per request)
        pass

    def preprocess(self, body: Union[bytes, dict], state: dict, collect_custom_statistics_fn=None) -> Any:
        # the request either carries the raw encoded image bytes,
        # or a dict with a "url" pointing at the image
        if isinstance(body, bytes):
            # raw stream of encoded image bytes
            try:
                image = Image.open(io.BytesIO(body)).convert("RGB")
            except Exception:
                # a ValueError would map to a 404; we want a 500, so raise anything else
                raise RuntimeError("Image could not be decoded")

        if isinstance(body, dict) and "url" in body.keys():
            # image passed by reference; fetch it first
            image_url = body.get("url")
            local_file = StorageManager.get_local_copy(remote_url=image_url)
            image = Image.open(local_file)

        image = ImageOps.grayscale(image).resize((28, 28))
        return np.array([np.array(image)])

    def postprocess(self, data: Any, state: dict, collect_custom_statistics_fn=None) -> dict:
        # shape the inference engine's return value into the REST response
        if not isinstance(data, np.ndarray):
            # should never happen
            return {"digit": -1}

        # data holds a probability per class (10 digit classes)
        return {"digit": int(data.flatten().argmax())}
