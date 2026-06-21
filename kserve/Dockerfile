# syntax=docker/dockerfile:1
# CPU-only PyTorch (no CUDA). Keep only headless OpenCV in the final image so
# cv2 does not depend on X11 / GL runtime libraries on slim images.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY kserve/requirements.txt /tmp/requirements.txt
# psutil (pulled in by kserve) sometimes has no matching wheel on linux-aarch64 + slim;
# gcc + python3-dev allow a source build. After installing dependencies, force
# the final image back to opencv-python-headless in case a transitive dependency
# (such as ultralytics) pulled in opencv-python.
RUN --mount=type=cache,target=/root/.cache/pip \
    apt-get update && apt-get install -y --no-install-recommends \
      gcc python3-dev \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --upgrade pip \
    && pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r /tmp/requirements.txt \
    && pip uninstall -y opencv-python opencv-contrib-python opencv-contrib-python-headless || true \
    # Uninstalling opencv-python can remove the shared cv2 module files; force-reinstall
    # headless OpenCV to restore them even if pip thinks it's already satisfied.
    && pip install --no-deps --force-reinstall opencv-python-headless \
    && python -c "import cv2; print(cv2.__version__)" \
    && apt-get purge -y gcc python3-dev \
    && apt-get autoremove -y --purge \
    && rm -rf /var/lib/apt/lists/*

COPY kserve/kserve_classifier.py /app/
COPY kserve/pipelines /app/pipelines
COPY config.yaml /app/config.yaml

EXPOSE 8080

CMD ["python", "kserve_classifier.py"]
