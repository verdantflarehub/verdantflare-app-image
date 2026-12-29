FROM docker.io/library/golang:1.25-bookworm AS muse-proxy
WORKDIR /src
ADD https://github.com/mengkzhaoyun/verdantflare-app-muse.git#b66825ba043967c4c04ea668fe5616d52e5e02d1:internal/domainproxy /src/
ENV CGO_ENABLED=0 GOWORK=off GOPROXY=off
RUN go mod init github.com/verdantflarehub/verdantflare-app-muse/internal/domainproxy && \
    go test ./... && go build -trimpath -buildvcs=false -o /muse-domain-proxy ./cmd

FROM scratch AS muse-client
ADD https://github.com/mengkzhaoyun/verdantflare-app-muse.git#b66825ba043967c4c04ea668fe5616d52e5e02d1:clients/python /client/

FROM docker.io/library/python:3.11.10-slim

ARG PYPI_INDEX_URL=https://pypi.org/simple
ARG SERVICE_VERSION=v0.3.36
LABEL org.opencontainers.image.source="https://github.com/verdantflarehub/verdantflare-app-image"
LABEL org.opencontainers.image.title="VerdantFlare Image MCP Server"
LABEL org.opencontainers.image.version="0.3.36"
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml .
RUN SERVICE_VERSION="${SERVICE_VERSION}" python3 -c "import os, tomllib; decl = tomllib.load(open('pyproject.toml', 'rb'))['project']['version'].strip(); raw = os.environ.get('SERVICE_VERSION', '').strip(); norm = raw[1:] if raw.startswith('v') else raw; assert not norm or norm == decl, f'SERVICE_VERSION ({raw}) != pyproject.toml ({decl})'"
ENV IMAGE_MCP_SERVICE_VERSION=${SERVICE_VERSION}
RUN pip install --no-cache-dir --index-url "${PYPI_INDEX_URL}" . && pip check

COPY src ./src
COPY --from=muse-proxy --chmod=0555 /muse-domain-proxy /usr/local/bin/muse-domain-proxy
COPY --from=muse-client /client/muse_*.py /opt/muse-client/
ENV PYTHONPATH=/opt/muse-client
RUN python3 -B -c "from muse_notice import Notice; from muse_collection import collection_session; from muse_execution import installed_creation; from muse_installation import creation_session, collect_original, private_server, text_host, image_reader, image_input_reader, image_frame_reader; from src.channel_authority import authorize; from src.tasks import TaskRecord; import muse_output, muse_studio, muse_video"
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1

CMD ["python3", "-m", "uvicorn", "src.server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
