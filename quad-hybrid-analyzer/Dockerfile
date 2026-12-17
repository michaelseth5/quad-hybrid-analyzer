FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
COPY quad_hybrid quad_hybrid
COPY api api
COPY artifacts/tfidf_41.joblib artifacts/rare_detector.joblib artifacts/
COPY artifacts/hybrid artifacts/hybrid
ENV QUAD_ARTIFACTS=/app/artifacts HF_HUB_OFFLINE=1
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
