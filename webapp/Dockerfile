FROM node:22-alpine AS frontend
WORKDIR /frontend
COPY webapp/frontend/package*.json ./
RUN npm ci
COPY webapp/frontend/ ./
RUN npm run build

FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git graphviz libgraphviz-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY imste ./imste
COPY webapp/requirements.txt ./webapp/requirements.txt
RUN pip install --no-cache-dir -e ".[preprocessing]" && \
    pip install --no-cache-dir fastapi uvicorn[standard] python-multipart \
      datashader pandas pillow networkx pydot pygraphviz \
      git+https://github.com/Xfcosta/NSPPK.git
COPY webapp/backend ./webapp/backend
COPY --from=frontend /frontend/dist ./webapp/frontend/dist
ENV IMSTE_WEBAPP_WORKSPACE=/workspace
EXPOSE 8000
CMD ["uvicorn", "webapp.backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
