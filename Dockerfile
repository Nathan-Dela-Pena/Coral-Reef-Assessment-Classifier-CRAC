# CRAC on Hugging Face Spaces (Docker SDK).
#
# Two things about this image are deliberate and easy to get wrong:
#
#   1. torch comes from the CPU wheel index. The default PyPI wheel bundles the
#      CUDA runtime -- torch alone measures 567 MB installed, and the GPU
#      libraries are dead weight on a CPU Space. Installing it first means the
#      unpinned `torch` in [deploy] is already satisfied, so the second pip call
#      cannot pull the CUDA build over the top of it.
#   2. The container runs as uid 1000. Spaces mounts its writable paths for that
#      user, and HF_HOME must point somewhere that user owns or torch's cache
#      lookups fail on a cold start.
FROM python:3.12-slim

RUN useradd --create-home --uid 1000 user
ENV HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Dependency layer first, so edits to the app do not reinstall 200 MB of torch.
COPY --chown=user:user pyproject.toml ./
COPY --chown=user:user crac ./crac
RUN pip install --no-cache-dir torch torchvision \
        --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -e ".[deploy]"

# The dashboard is served by the API itself, mounted at / (crac/api/main.py).
COPY --chown=user:user dashboard ./dashboard

# Runtime data. The model and the DuckDB file are gitignored in the GitHub repo
# and must be force-added to the Space repo -- see DEPLOY.md. Without them the
# app still boots: /health reports model_loaded: false and the site endpoints
# return 503, which is the honest failure rather than a crash loop.
COPY --chown=user:user data ./data

USER user

# Spaces routes the public URL to app_port from README.md; 7860 is its default.
EXPOSE 7860
CMD ["uvicorn", "crac.api.main:app", "--host", "0.0.0.0", "--port", "7860"]
