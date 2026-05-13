# Multi-stage build:
#   1. golang:1.23-alpine compila o binário estático (CGO_ENABLED=0)
#   2. scratch (imagem zero) recebe só o binário. ~12MB total.
#
# Vantagens vs Python:
#   - Imagem ~10MB (Python slim era ~250MB com deps)
#   - Startup <50ms (Python era 5-10s carregando libs)
#   - Sem libs nativas a se preocupar (libgomp, etc)

FROM golang:1.23-alpine AS builder

WORKDIR /src

COPY go.mod ./
# go.sum não existe ainda (zero deps). Se adicionar deps depois, copia.

COPY cmd ./cmd
COPY internal ./internal

# CGO_ENABLED=0 → binário 100% Go, sem dep de glibc. Permite rodar em scratch.
# -ldflags "-s -w" → strip debug info, ~30% menor.
ENV CGO_ENABLED=0
RUN go build -ldflags="-s -w" -o /out/api ./cmd/api

# ---------- imagem final ----------
FROM scratch

COPY --from=builder /out/api /api

ENV DATA_DIR=/data \
    PORT=8080

EXPOSE 8080

ENTRYPOINT ["/api"]
