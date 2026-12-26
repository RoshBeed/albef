# The demo's code and its Python packages. No model weights: the first run downloads them into /models.
# Built from the top of the repo, because the demo uses the same model code as the training.
FROM python:3.13-slim
WORKDIR /app
COPY demo/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN useradd --create-home demo && mkdir /models && chown demo /models
COPY albef.py data.py reader.py demo/server.py demo/index.html demo/samples.json ./
USER demo
ENV HF_HOME=/models HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1
VOLUME /models
EXPOSE 8000
CMD ["python", "server.py"]
