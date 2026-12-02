ARG BUILD_FROM=alpine:3.20
FROM ${BUILD_FROM} AS builder

RUN apk add --no-cache \
    g++ \
    cmake \
    ninja \
    git \
    curl \
    linux-headers

WORKDIR /src

# Build NCNN as a static library (libncnn.a), no Vulkan/OpenMP for bulletproof musl static linking
RUN git clone --depth 1 --branch 20240820 https://github.com/Tencent/ncnn.git /src/ncnn \
    && cmake -S /src/ncnn -B /src/ncnn/build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/usr/local \
        -DNCNN_SHARED_LIB=OFF \
        -DNCNN_VULKAN=OFF \
        -DNCNN_OPENMP=OFF \
        -DNCNN_BUILD_EXAMPLES=OFF \
        -DNCNN_BUILD_TOOLS=OFF \
        -DNCNN_BUILD_BENCHMARK=OFF \
        -DNCNN_BUILD_TESTS=OFF \
        -DNCNN_PYTHON=OFF \
    && cmake --build /src/ncnn/build --parallel \
    && cmake --install /src/ncnn/build

# Fetch header-only C++ libraries (stb_image, cpp-httplib, nlohmann/json)
RUN mkdir -p /src/include \
    && curl -fsSL https://raw.githubusercontent.com/nothings/stb/master/stb_image.h -o /src/include/stb_image.h \
    && curl -fsSL https://raw.githubusercontent.com/yhirose/cpp-httplib/v0.18.0/httplib.h -o /src/include/httplib.h \
    && curl -fsSL https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp -o /src/include/json.hpp

COPY src/main.cpp /src/main.cpp

# Compile 100% statically linked Modern C++20 binary (stripped)
RUN g++ -std=c++20 -O3 -DNDEBUG -static -s \
    -I/src/include -I/usr/local/include \
    /src/main.cpp \
    /usr/local/lib/libncnn.a \
    -lpthread \
    -o /yolo-sidecar \
    && mkdir -p /rootfs/tmp /rootfs/data \
    && chmod 1777 /rootfs/tmp \
    && file /yolo-sidecar || true

# Final runtime image: FROM scratch (single static binary + bundled model)
FROM scratch

ENV HOST=0.0.0.0 \
    PORT=8765 \
    MODEL_DIR=/models/yolov8n_ncnn_model \
    INPUT_SIZE=640 \
    NUM_THREADS=2

COPY --from=builder /rootfs /
COPY --from=builder /yolo-sidecar /yolo-sidecar
COPY models /models

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD ["/yolo-sidecar", "--healthcheck"]

ENTRYPOINT ["/yolo-sidecar"]
