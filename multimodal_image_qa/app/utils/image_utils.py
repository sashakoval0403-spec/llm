import base64
from io import BytesIO
from PIL import Image
import re


def process_base64_image(base64_string: str) -> Image.Image:
    # Remove metadata prefix (e.g., "data:image/png;base64,") if present
    base64_data = re.sub('^data:image/.+;base64,', '', base64_string)

    try:
        image_bytes = base64.b64decode(base64_data)
        image = Image.open(BytesIO(image_bytes)).convert('RGB')
        return image
    except Exception as e:
        raise ValueError(f"Invalid image format or corrupted base64 data: {e}")