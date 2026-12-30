# XCcv 推理服务基镜像（Linux，pip 安装形态）——可选附录
#
# 平台在 Linux 已可原生运行与部署（install.sh + xccv/service/install_service.sh
# 注册 systemd），容器只是把解释器与依赖一次固化的可选交付形态，非必需。
#
# 前置：产物已由 `python tools/build_wheels.py -o dist` 构建并过内容断言门。
# 构建（VERSION=xccv/__init__.py 的版本）：
#   docker build -f docker/Dockerfile --build-arg VERSION=0.9.0 -t xccv-service:0.9.0 .
# 运行（跨机部署：显式监听地址 + API Key 走部署平台配置，见使用手册/SECURITY）：
#   docker run -d -p 8600:8600 -v xccv-data:/data xccv-service:0.9.0
#   curl http://127.0.0.1:8600/v1/health
#
# 默认不含 torch（纯 ONNX / OpenVINO 模型服务，镜像更小）；需加载 .pt 模型时
# 构建 --build-arg WITH_TORCH=1（装 CPU 版 torch/torchvision，口径同 README 版本矩阵）。

FROM python:3.11-slim

ARG VERSION
ARG WITH_TORCH=0

# OpenCV 运行库
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY dist/xccv-${VERSION}-py3-none-any.whl /wheels/

# 单 wheel 安装（基础依赖随包自动解析）
RUN pip install --no-cache-dir /wheels/*.whl \
    && rm -rf /wheels

# 可选 CPU 版 torch（.pt 模型加载需要；--build-arg WITH_TORCH=1 启用）
RUN if [ "$WITH_TORCH" = "1" ]; then \
        pip install --no-cache-dir "torch==2.7.1+cpu" "torchvision==0.22.1+cpu" \
            --index-url https://download.pytorch.org/whl/cpu; \
    fi

# 运行数据根（日志/权重/服务配置），绝不写 site-packages
ENV XCCV_HOME=/data
VOLUME ["/data"]

RUN useradd -m xccv \
    && mkdir -p /data \
    && chown -R xccv:xccv /data
USER xccv

EXPOSE 8600

# 推理服务（/v1/health 无需 Key，供监控探活；业务端点要求 API Key）
CMD ["python", "-m", "xccv.cli", "service", "--host", "0.0.0.0", "--port", "8600"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8600/v1/health', timeout=4)"]
