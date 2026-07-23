"""
RunPod Serverless worker — FLUX.1-dev + per-companion LoRA image generation.

Scales to zero when idle. On each request it ensures the right companion LoRA is
loaded (cached on the network volume so it's only downloaded once), renders the
image, and — if the app passed a signed PUT url — uploads the PNG straight to the
app's Firebase Storage and returns the object path. Otherwise returns base64.

Input (job["input"]):
  prompt        (str)   full prompt, identity-lock already prepended by the app
  companion_id  (str)   used to cache the LoRA on the volume
  lora_url      (str)   signed READ url to the companion's .safetensors
  put_url       (str?)  signed PUT url in the app's bucket to upload the result
  width,height,steps,guidance,lora_scale,seed  (optional; sensible defaults)
"""
import os, io, base64, urllib.request, runpod, torch
from diffusers import FluxPipeline

VOL = "/runpod-volume"
os.environ.setdefault("HF_HOME", f"{VOL}/hf")   # cache the 24GB base model on the volume
_pipe = None
_loaded = None

def get_pipe():
    global _pipe
    if _pipe is None:
        _pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16)
        _pipe.enable_model_cpu_offload()
    return _pipe

def ensure_lora(url, cid):
    global _loaded
    path = f"{VOL}/loras/{cid}.safetensors"
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(url, path)
    if _loaded != cid:
        p = get_pipe()
        try: p.unload_lora_weights()
        except Exception: pass
        p.load_lora_weights(path)
        _loaded = cid

def handler(job):
    i = job["input"]
    ensure_lora(i["lora_url"], i.get("companion_id", "default"))
    p = get_pipe()
    g = torch.Generator("cpu")
    if i.get("seed") is not None: g = g.manual_seed(int(i["seed"]))
    img = p(
        i["prompt"],
        num_inference_steps=int(i.get("steps", 28)),
        guidance_scale=float(i.get("guidance", 3.5)),
        width=int(i.get("width", 768)), height=int(i.get("height", 1024)),
        joint_attention_kwargs={"scale": float(i.get("lora_scale", 0.95))},
        generator=g,
    ).images[0]
    buf = io.BytesIO(); img.save(buf, format="PNG"); data = buf.getvalue()
    put = i.get("put_url")
    if put:
        req = urllib.request.Request(put, data=data, method="PUT", headers={"Content-Type": "image/png"})
        urllib.request.urlopen(req)
        return {"ok": True, "uploaded": True}
    return {"ok": True, "image_b64": base64.b64encode(data).decode()}

runpod.serverless.start({"handler": handler})
