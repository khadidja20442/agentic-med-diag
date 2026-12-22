"""Local CPU research inference. Images never leave loopback."""
import base64
import http.client
import io
import json
from .core import LABELS
from .vision import Vision

ALIAS = "medgemma-local"

def local_json(method, path, payload=None, timeout=15):
    connection = http.client.HTTPConnection("127.0.0.1", 8081, timeout=timeout)
    try:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        connection.request(method, path, body=body, headers={"Content-Type":"application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Local llama.cpp returned HTTP {response.status}")
        return json.loads(response.read())
    except (OSError, http.client.HTTPException) as e:
        raise RuntimeError("Local llama.cpp unavailable; inspect its terminal.") from e
    finally:
        connection.close()

class GGUFVision(Vision):
    """Reuse original DenseNet preprocessing and fusion, replace only MedGemma inference."""
    def __init__(self, checkpoint, thresholds):
        import torch
        import numpy as np
        from torchvision import models, transforms
        self.torch = torch
        self.device = "cpu"
        self.model_id = "unsloth/medgemma-4b-it-GGUF:Q4_K_M"
        if local_json("GET", "/health").get("status") != "ok":
            raise RuntimeError("Local MedGemma is not ready")
        if ALIAS not in {m.get("id") for m in local_json("GET", "/v1/models").get("data", [])}:
            raise RuntimeError("Unexpected local model alias")
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.labels = list(data["image_labels"])
        if not set(LABELS) <= set(self.labels):
            raise ValueError("Checkpoint lacks required labels")
        self.dense = models.densenet121(weights=None)
        self.dense.classifier = torch.nn.Linear(self.dense.classifier.in_features, len(self.labels))
        self.dense.load_state_dict(data["model_state_dict"], strict=True)
        self.dense.eval()
        with np.load(thresholds, allow_pickle=False) as t:
            mapping = dict(zip(t["labels"].astype(str), t["thresholds"].astype(float)))
        self.thresholds = [float(mapping[x]) for x in self.labels]
        if not all(0 <= x <= 1 for x in self.thresholds):
            raise ValueError("Invalid thresholds")
        self.transform = transforms.Compose([transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

    def generate(self, image, prompt):
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        payload = {"model":ALIAS,"messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":uri}},
            {"type":"text","text":prompt}
        ]}],"temperature":0,"max_tokens":400,"stream":False}
        result = local_json("POST", "/v1/chat/completions", payload, timeout=900)
        choice = result["choices"][0]
        value = choice["message"]["content"]
        if not isinstance(value,str) or not value.strip():
            raise RuntimeError("Local model returned empty text")
        if choice.get("finish_reason") == "length":
            raise RuntimeError("Report was truncated; inspect context and token settings")
        return value.strip()
