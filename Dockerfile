FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
RUN useradd --create-home --uid 1000 appuser
COPY --chown=appuser:appuser app.py ./
COPY --chown=appuser:appuser retina/ ./retina/
COPY --chown=appuser:appuser docs/ ./docs/
COPY --chown=appuser:appuser artifacts/retinal.onnx artifacts/inference.json ./artifacts/
COPY --chown=appuser:appuser results/metrics.json ./results/
USER appuser
EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
