"""Send a single camera image and a text prompt to the local SAM 3 service."""

from base64 import b64decode
from io import BytesIO

import numpy as np
from PIL import Image
import requests


def segment(rgb, text, threshold):
    """Yield nonempty instance masks in descending confidence order."""
    image = BytesIO()
    Image.fromarray(rgb).save(image, format="PNG")
    with requests.Session() as session:
        session.trust_env = False
        response = session.post(
            "http://127.0.0.1:8000/segment",
            files={"image": ("camera.png", image.getvalue(), "image/png")},
            data={"prompt": text, "threshold": threshold},
            allow_redirects=False,
            timeout=60,
        )
    response.raise_for_status()
    result = response.json()
    for score, encoded in zip(result["scores"], result["masks"]):
        pixels = np.asarray(Image.open(BytesIO(b64decode(encoded))), dtype=bool)
        if pixels.any():
            yield score, pixels
