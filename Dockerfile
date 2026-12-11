# One image for the API, the dashboard and the pipeline jobs.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 CICD_ROOT=/app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/*
# actionlint adds extra checks to the workflow health check (/pipeline/check); pinned version
ARG ACTIONLINT_VERSION=1.7.12
RUN ARCH=$(dpkg --print-architecture) && curl -fsSL \
    "https://github.com/rhysd/actionlint/releases/download/v${ACTIONLINT_VERSION}/actionlint_${ACTIONLINT_VERSION}_linux_${ARCH}.tar.gz" \
    | tar -xz -C /usr/local/bin actionlint && actionlint -version
WORKDIR /app
COPY requirements.txt requirements-dev.txt ./
RUN pip install -r requirements.txt streamlit plotly
COPY pyproject.toml params.yaml ./
COPY src ./src
RUN pip install --no-deps -e .
COPY dashboard ./dashboard
COPY .streamlit ./.streamlit
COPY showcase ./showcase
COPY scripts ./scripts
# models/ and data/ are mounted as volumes (docker-compose) or baked in by the CD pipeline
COPY models ./models
# offline evaluation results (e.g. reports/external_eval.json) shown by the dashboard
COPY reports ./reports
EXPOSE 8000 8501
# PORT is set by hosting platforms such as Render; it defaults to 8000 locally / in docker-compose.
ENV PORT=8000
HEALTHCHECK --interval=30s --timeout=5s CMD curl -fs http://localhost:${PORT}/health || exit 1
CMD ["sh", "-c", "uvicorn cicd_predictor.api.main:app --host 0.0.0.0 --port ${PORT}"]
