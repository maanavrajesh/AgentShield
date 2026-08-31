# syntax=docker/dockerfile:1

# ---------------------------------------------------------------------------
# Stage 1 — build a fully static gateway binary.
# ---------------------------------------------------------------------------
FROM golang:1.23-alpine AS build

WORKDIR /src

ENV CGO_ENABLED=0 \
    GOOS=linux

# Deliberately no standalone `go mod download` layer: with no arguments it
# walks test-only indirect requirements as well, and one of them
# (github.com/rogpeppe/go-internal) declares `go >= 1.25`, which this pinned
# toolchain refuses even though the server binary never links it. `go build`
# fetches exactly the modules the binary needs; the cache mounts below keep
# repeat builds fast without baking a module cache into the image.
COPY . .

RUN --mount=type=cache,target=/go/pkg/mod \
    --mount=type=cache,target=/root/.cache/go-build \
    go build -trimpath -ldflags="-s -w" -o /out/gateway ./cmd/server

# ---------------------------------------------------------------------------
# Stage 2 — static busybox, used only to give the distroless image a
# healthcheck client (`wget`). It is a single statically linked binary.
# ---------------------------------------------------------------------------
FROM busybox:1.37-musl AS busybox

# ---------------------------------------------------------------------------
# Stage 3 — minimal non-root runtime.
#
# main.go reads its migrations and policy file from disk at startup, so both
# gateway/migrations/ and gateway/config/policies.yaml must ship in the image.
# ---------------------------------------------------------------------------
FROM gcr.io/distroless/static-debian12:nonroot AS runtime

WORKDIR /app

COPY --from=busybox /bin/busybox /usr/bin/busybox
COPY --from=build /out/gateway /app/gateway
COPY --from=build /src/migrations /app/migrations
COPY --from=build /src/config /app/config

ARG AGENTSHIELD_GATEWAY_VERSION=dev
ENV AGENTSHIELD_ADDR=:8080 \
    AGENTSHIELD_MIGRATIONS_PATH=/app/migrations \
    AGENTSHIELD_POLICY_PATH=/app/config/policies.yaml \
    AGENTSHIELD_GATEWAY_VERSION=${AGENTSHIELD_GATEWAY_VERSION}

EXPOSE 8080

# distroless :nonroot is uid/gid 65532.
USER nonroot:nonroot

HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=5 \
  CMD ["/usr/bin/busybox", "wget", "--quiet", "--spider", "http://127.0.0.1:8080/ready"]

ENTRYPOINT ["/app/gateway"]
