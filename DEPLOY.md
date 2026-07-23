# RunPod Serverless deploy — nrsnova image worker (GitHub build path)

Goal: a scale-to-zero endpoint that renders FLUX + a companion LoRA. ~$0.01–0.03/image, $0 idle.

## 1. Put the worker on GitHub
Create a new repo (e.g. `nrsnova-worker`) containing just these two files:
- `handler.py`
- `Dockerfile`
Push to GitHub (public or private — RunPod supports both once you connect the account).

## 2. Create a Network Volume (holds FLUX + the LoRAs, so cold starts are fast)
RunPod → Storage → Network Volume → ~50 GB, in a datacenter that has A100/L40S serverless.

## 3. Create the Serverless Endpoint
RunPod → Serverless → New Endpoint → **GitHub** → pick the `nrsnova-worker` repo.
- GPU: 48 GB (A100 80GB / L40S).  Min workers: 0.  Max workers: 2–3.  Idle timeout: ~5s.  FlashBoot: on.
- Attach the **Network Volume** at mount path `/runpod-volume`.
- Env var: `HF_TOKEN` = your Hugging Face read token (to download FLUX.1-dev the first time).
- Deploy. RunPod builds the image from the repo.

## 4. Warm the volume once (first request caches the 24GB base model)
Send one test request (RunPod console → your endpoint → "Run"), input:
```json
{ "input": { "prompt": "nrsnova, jet-black wavy hair, close-up portrait",
  "companion_id": "nurse-nova",
  "lora_url": "<a temporary signed READ url to the LoRA>" } }
```
First run downloads FLUX into the volume (~few min); every run after is fast.

## 5. Wire into the app
- `.env`:  `MEDIA_BACKEND=runpod`,  `RUNPOD_ENDPOINT_ID=<id>`,  `RUNPOD_API_KEY=<already set>`.
- Run: `node scripts/upload-lora-to-bucket.mjs nurse-nova` then `node scripts/seed-companion-lora.mjs nurse-nova`.
- The `runpod` adapter (added to generate-media/route.ts) signs a fresh LoRA read-url + an output write-url per request and calls `https://api.runpod.ai/v2/<id>/runsync`.

The app never ships the LoRA in the request — it passes short-lived signed URLs, and the worker uploads the finished PNG straight to your bucket under `nc_chat_*`.
