# Astro Runtime Dockerfile
# Optimized for Airflow with dbt, PyTorch, and MLflow

FROM quay.io/astronomer/astro-runtime:11.0.0

# Install system dependencies
USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

USER astro

# Install Python dependencies
COPY requirements-airflow.txt .
RUN pip install --no-cache-dir -r requirements-airflow.txt

# Install dbt packages
COPY dbt/packages.yml /usr/local/airflow/dbt/packages.yml
RUN cd /usr/local/airflow/dbt && dbt deps || true
