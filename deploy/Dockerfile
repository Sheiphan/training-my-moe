# The inference server as a container (inference spec task 23, Requirement 13.4; journal 064). BUILT once (linux/arm64, 8.57 GB: the
# lock file pulls the CUDA torch build), and its entrypoint ran (`--help`, non-root uid 10001). NOT run on a GPU node or in a cluster.
#
#   docker build -f deploy/Dockerfile -t qwenmoe-serve:dev .
#   docker run --gpus all -p 8000:8000 -v /path/to/checkpoints:/models:ro qwenmoe-serve:dev \
#       --checkpoint /models/model.pt --host 0.0.0.0 --device cuda
#
# The checkpoint is NOT baked into the image: it is large, changes on a different schedule from the code, and a model that
# takes minutes to load is exactly why the manifests have a startup probe. Mount it (a PVC in deploy/k8s/deployment.yaml).
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./
# dependencies first: this layer is rebuilt only when the lock file changes, not on every code edit
RUN uv sync --frozen --no-dev --no-install-project
# pyproject.toml names README.md as the package readme, so the project install fails without it (found by actually building)
COPY README.md ./
COPY qwenmoe ./qwenmoe
COPY configs ./configs
COPY scripts/serve.py scripts/bench_engine.py ./scripts/
RUN uv sync --frozen --no-dev

FROM python:3.12-slim
RUN useradd --create-home --uid 10001 serve
WORKDIR /app
COPY --from=build --chown=serve:serve /app /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
USER serve
EXPOSE 8000
# exec-form ENTRYPOINT: python is PID 1 and gets SIGTERM (what Kubernetes sends) itself, with no shell in between to swallow it.
# serve.py installs the handler that starts the drain.
ENTRYPOINT ["python", "scripts/serve.py"]
CMD ["--host", "0.0.0.0", "--port", "8000"]
