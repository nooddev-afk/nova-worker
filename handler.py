"""
RunPod Serverless worker — FLUX.1-dev + per-companion LoRA image generation.

CRITICAL ORDERING: HF env vars are set BEFORE importing diffusers/huggingface_hub
(they freeze cache paths at import time — setting them later is silently ignored,
which is exactly the bug that sent 34GB of FLUX at the 5GB container disk).
We ALSO pass cache_dir explicitly, so the volume is used even if env plumbing
changes. And we fail fast with a clear error if the volume isn't mounted.
"""
import os

VOL = "/runpod-volume"
CACHE = f"{VOL}/hf"
os.environ["HF_HOME"] = CACHE
os.environ["HF_HUB_CACHE"] = f"{CACHE}/hub"
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # classic HTTP downloader — reliable on volumes

import io, base64, urllib.request, runpod, torch  # noqa: E402
from diffusers import FluxPipeline  # noqa: E402

_pipe = None
_loaded = None


def _require_volume():
    if not os.path.isdir(VOL):
        raise RuntimeError(
            "NETWORK VOLUME NOT MOUNTED at /runpod-volume — attach a network volume "
            "to the endpoint (Edit endpoint → Network volumes) and terminate stale workers."
        )
    os.makedirs(CACHE, exist_ok=True)


def get_pipe():
    global _pipe
    if _pipe is None:
        _require_volume()
        _pipe = FluxPipeline.from_pretrained(
            "black-forest-labs/FLUX.1-dev",
            torch_dtype=torch.bfloat16,
            cache_dir=f"{CACHE}/hub",  # explicit — volume, not container disk
        )
        _pipe.enable_model_cpu_offload()
    return _pipe


def ensure_lora(url, cid):
    global _loaded
    _require_volume()
    path = f"{VOL}/loras/{cid}.safetensors"
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(url, path)
    if _loaded != cid:
        p = get_pipe()
        try:
            p.unload_lora_weights()
        except Exception:
            pass
        p.load_lora_weights(path)
        _loaded = cid


def handler(job):
    i = job["input"]
    ensure_lora(i["lora_url"], i.get("companion_id", "default"))
    p = get_pipe()
    g = torch.Generator("cpu")
    if i.get("seed") is not None:
        g = g.manual_seed(int(i["seed"]))
    img = p(
        i["prompt"],
        num_inference_steps=int(i.get("steps", 28)),
        guidance_scale=float(i.get("guidance", 3.5)),
        width=int(i.get("width", 768)),
        height=int(i.get("height", 1024)),
        joint_attention_kwargs={"scale": float(i.get("lora_scale", 0.95))},
        generator=g,
    ).images[0]
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()
    put = i.get("put_url")
    if put:
        req = urllib.request.Request(put, data=data, method="PUT", headers={"Content-Type": "image/png"})
        urllib.request.urlopen(req)
        return {"ok": True, "uploaded": True}
    return {"ok": True, "image_b64": base64.b64encode(data).decode()}


runpod.serverless.start({"handler": handler})
