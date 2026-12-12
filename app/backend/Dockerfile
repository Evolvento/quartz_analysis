FROM python:3.11-slim

WORKDIR /workspace

COPY backend/requirements*.txt /workspace/app/backend/
RUN pip install --no-cache-dir -r /workspace/app/backend/requirements-torch-cpu.txt
RUN pip install --no-cache-dir -r /workspace/app/backend/requirements.txt

COPY backend /workspace/app/backend
RUN mkdir -p /workspace/app/backend/models/ecpn /workspace/grain-size-analysis-tools

ENV PYTHONPATH=/workspace/app \
    MODELS_DIR=/workspace/app/backend/models \
    ECPN_MODELS_DIR=/workspace/app/backend/models/ecpn \
    ECPN_DIR=/workspace/app/backend/models/ecpn \
    GSAT_DIR=/workspace/grain-size-analysis-tools

EXPOSE 8000

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
