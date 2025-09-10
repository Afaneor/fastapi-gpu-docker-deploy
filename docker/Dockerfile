FROM nvidia/cuda:12.8.0-cudnn-devel-ubuntu22.04 AS cuda-base

ENV DEBIAN_FRONTEND=noninteractive

# Установка Python 3.11
RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common wget curl build-essential \
  && add-apt-repository ppa:deadsnakes/ppa \
  && apt-get update \
  && apt-get install -y --no-install-recommends python3.11 python3.11-dev python3.11-distutils \
  && wget https://bootstrap.pypa.io/get-pip.py \
  && python3.11 get-pip.py \
  && rm get-pip.py \
  && apt-get clean && rm -rf /var/lib/apt/lists/*

# Установка Poetry
ENV POETRY_VERSION=2.1.2 \
    POETRY_VIRTUALENVS_CREATE=false \
    POETRY_CACHE_DIR='/var/cache/pypoetry' \
    PYSETUP_PATH="/opt/pysetup" \
    VENV_PATH="/opt/pysetup/.venv" \
    LANG=ru_RU.UTF-8 \
    LC_ALL=ru_RU.UTF-8 \
    LANGUAGE=ru_RU.UTF-8

ENV PATH="$VENV_PATH/bin:$PATH"

RUN python3.11 -m pip install "poetry==$POETRY_VERSION"

# Общие настройки и копирование зависимостей
FROM cuda-base AS builder
WORKDIR $PYSETUP_PATH
COPY poetry.lock pyproject.toml ./
RUN poetry install --without dev

# Development stage
FROM builder AS development
RUN poetry install
WORKDIR /app

# Production stage
FROM builder AS production
COPY ./app /app/app
COPY pyproject.toml /app/pyproject.toml
WORKDIR /app
CMD ["python3.11", "app/main.py"]
