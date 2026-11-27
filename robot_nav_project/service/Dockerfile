# SEE YOU COMING prediction service: FastAPI + ONNX Runtime (CPU), no PyTorch, no simulator.
# Build from the PROJECT folder (the .dockerignore there keeps the image small):
#     docker build -f service/Dockerfile -t see-you-coming:1.0 .
#     docker run --rm -p 8000:8000 see-you-coming:1.0        ->  http://localhost:8000/docs
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ORT_THREADS=1
WORKDIR /app

COPY service/requirements.txt service/requirements.txt
RUN pip install --no-cache-dir -r service/requirements.txt

COPY yolo_onnx.py ./
COPY results/onnx/lstm_v3.onnx results/onnx/lstm_v3.json results/onnx/yolo11n_sim_960_night.onnx results/onnx/
COPY service/ service/

# run as a normal user, not root
RUN useradd --create-home --uid 1000 syc && chown -R syc /app
USER syc

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status == 200 else 1)"
# one worker process: the metrics live in its memory (several workers would each count separately);
# FastAPI runs requests in a thread pool and ONNX Runtime releases the GIL, so one process is enough here
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]
