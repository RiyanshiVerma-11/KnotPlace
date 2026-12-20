import json
import os
import uuid
import boto3
from google import genai
from google.genai import types

S3_BUCKET = os.getenv("S3_BUCKET_NAME", "")
AWS_REGION = os.getenv("AWS_REGION", "ap-south-1")


def upload_to_s3(image_bytes: bytes, content_type: str = "image/png") -> str:
    if not S3_BUCKET:
        return "local-mode-no-bucket"
    s3 = boto3.client("s3", region_name=AWS_REGION)
    ext = "png" if "png" in content_type else "jpg"
    key = f"room-scans/{uuid.uuid4().hex}.{ext}"
    s3.put_object(Bucket=S3_BUCKET, Key=key, Body=image_bytes, ContentType=content_type)
    return key


def scan_room_photo(image_bytes: bytes, room_width_m: float = 28.0, room_depth_m: float = 24.0, content_type: str = "image/png"):
    s3_key = upload_to_s3(image_bytes, content_type=content_type)

    client = genai.Client()
    prompt = """
    Analyze this photo of an indoor wedding hall or banquet room.
    Identify all visible:
    - "door" (entrances, exits, gates)
    - "window" (large glass panes, openable windows, draft sources)
    - "heater" (patio heaters, fireplaces, bonfires, warm heating lamps)

    Return ONLY valid JSON matching this schema:
    {
      "estimated_room_shape": "rectangular | square | L-shaped",
      "objects": [
        {
          "kind": "door | window | heater",
          "norm_x": 0.0,
          "norm_y": 0.0,
          "confidence": 0.0
        }
      ]
    }
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=content_type or "image/png"),
            prompt,
        ],
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )

    data = json.loads(response.text)
    env_objects = []
    for idx, obj in enumerate(data.get("objects", [])):
        kind = obj.get("kind", "window")
        env_objects.append({
            "id": f"scan_{idx}",
            "kind": kind,
            "x": round(float(obj.get("norm_x", 0.5)) * room_width_m, 1),
            "y": round(float(obj.get("norm_y", 0.5)) * room_depth_m, 1),
            "power": 8.0 if kind == "heater" else 6.0,
        })

    return {
        "s3_key": s3_key,
        "room_shape": data.get("estimated_room_shape", "rectangular"),
        "env_objects": env_objects,
    }
