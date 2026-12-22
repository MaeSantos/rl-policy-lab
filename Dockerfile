FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SDL_VIDEODRIVER=dummy

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY app ./app

RUN pip install --upgrade pip && \
    pip install --extra-index-url https://download.pytorch.org/whl/cpu torch && \
    pip install .

EXPOSE 8000

CMD ["uvicorn", "rl_policy_lab.api:app", "--host", "0.0.0.0", "--port", "8000"]
