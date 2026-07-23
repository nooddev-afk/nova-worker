# FLUX-ready base (torch + diffusers already version-matched, same image we trained on)
FROM ostris/aitoolkit:latest
RUN pip install --no-cache-dir runpod
COPY handler.py /handler.py
CMD ["python", "-u", "/handler.py"]
