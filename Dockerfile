FROM python:3.11-slim-bookworm

# 容器内以非 root 用户运行；权重与代码随镜像分发，也可用 compose 挂载覆盖。
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    QC_WEIGHTS_DIR=/app/weights \
    QC_HOST=0.0.0.0 \
    QC_PORT=8000 \
    OPENBLAS_NUM_THREADS=2 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

WORKDIR /app

# 先装依赖（利用层缓存）。requirements.lock 为实测冻结的完整依赖版本。
COPY requirements.txt requirements.lock ./
RUN pip install --no-cache-dir -r requirements.txt

# 拷贝服务代码、本地 float64 权重样例与示例。
COPY app ./app
COPY scripts ./scripts
COPY examples ./examples
COPY weights ./weights

RUN chmod +x /app/scripts/docker_entrypoint.sh \
    && useradd --create-home --uid 10001 qc \
    && chown -R qc:qc /app
USER qc

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status==200 else 1)"

# 入口负责在权重清单缺失时生成样例；随后启动与本地自测相同的 uvicorn 命令。
ENTRYPOINT ["/app/scripts/docker_entrypoint.sh"]
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
