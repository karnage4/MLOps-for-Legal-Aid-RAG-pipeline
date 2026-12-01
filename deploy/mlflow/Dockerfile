FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=5000 \
    MLFLOW_DATA_DIR=/mlflow-data \
    MLFLOW_SERVER_ALLOWED_HOSTS=*.azurecontainerapps.io,localhost:* \
    MLFLOW_AUTH_ADMIN_USERNAME=admin \
    MLFLOW_AUTH_CONFIG_PATH=/opt/mlflow/basic_auth.ini

WORKDIR /opt/mlflow

COPY requirements.txt /opt/mlflow/requirements.txt
RUN pip install --no-cache-dir -r /opt/mlflow/requirements.txt \
    && useradd --create-home --uid 10001 mlflow \
    && mkdir -p /mlflow-data /seed \
    && chown -R mlflow:mlflow /mlflow-data /seed /opt/mlflow

COPY --chown=mlflow:mlflow seed/ /seed/
COPY --chown=mlflow:mlflow basic_auth.ini /opt/mlflow/basic_auth.ini
COPY --chown=mlflow:mlflow entrypoint.sh /opt/mlflow/entrypoint.sh
RUN chmod 0555 /opt/mlflow/entrypoint.sh

USER mlflow
WORKDIR /mlflow-data

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
  CMD python -c "import os,urllib.request; r=urllib.request.Request('http://127.0.0.1:'+os.getenv('PORT','5000')+'/health'); r.add_header('Authorization','Basic '+__import__('base64').b64encode((os.getenv('MLFLOW_AUTH_ADMIN_USERNAME','admin')+':'+os.environ['MLFLOW_AUTH_ADMIN_PASSWORD']).encode()).decode()); raise SystemExit(0 if urllib.request.urlopen(r,timeout=5).status==200 else 1)"

ENTRYPOINT ["/opt/mlflow/entrypoint.sh"]
