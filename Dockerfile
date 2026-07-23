# Lean inference image — official PyTorch CUDA runtime + only what FLUX
# inference needs. (The ostris/aitoolkit training image broke RunPod's builder:
# huge base + a pip env that rejects new installs. Inference doesn't need it.)
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

RUN pip install --no-cache-dir \
    runpod \
    diffusers \
    transformers \
    accelerate \
    sentencepiece \
    protobuf \
    safetensors \
    peft \
    pillow

COPY handler.py /handler.py
CMD ["python", "-u", "/handler.py"]
