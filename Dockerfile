FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY models/model_v1.joblib models/preprocessor_v1.joblib models/feature_names.json ./models/

ENV API_PORT=8000
ENV MODEL_FILE=models/model_v1.joblib
ENV PREPROCESSOR_FILE=models/preprocessor_v1.joblib
ENV FEATURES_FILE=models/feature_names.json
ENV MODEL_VERSION=1.0.0

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]