# 04 — Docker + nginx

Empacotamento e topologia da Rinha. Diferenças significativas vs Python.

## Dockerfile

```dockerfile
FROM golang:1.23-alpine AS builder
WORKDIR /src
COPY go.mod ./
COPY cmd ./cmd
COPY internal ./internal
ENV CGO_ENABLED=0
RUN go build -ldflags="-s -w" -o /out/api ./cmd/api

FROM scratch
COPY --from=builder /out/api /api
ENV DATA_DIR=/data PORT=8080
EXPOSE 8080
ENTRYPOINT ["/api"]
```

### `FROM golang:1.23-alpine` (stage 1)

Imagem com compilador Go. Alpine = pequena (~300MB). Stage 1 é descartado depois.

### `CGO_ENABLED=0`

Padrão Go usa **CGO** pra `net` (resolver DNS). CGO precisa de glibc. Como Alpine usa **musl libc** (não glibc), poderia haver incompatibilidade. `CGO_ENABLED=0` força Go puro — sem deps de libc, sem nada.

### `-ldflags="-s -w"`

- `-s`: remove tabela de símbolos.
- `-w`: remove debug info DWARF.

Binário fica ~30% menor. Não tem debug no container Rinha mesmo.

### `FROM scratch` (stage 2)

`scratch` é a imagem **zero**: sem nada. Nem `/bin/sh`. Só o que copiarmos.

Resultado: imagem final = **apenas o binário Go**. ~10MB.

Vantagens:

- Superfície de ataque mínima (não tem `sh`, não tem `ls`, nada).
- Pull/push super rápido.
- Layers menores.

Desvantagens:

- Sem `bash` pra debug (`docker exec ... bash` não funciona).
- Solução: pra debug, use `FROM alpine` no lugar de scratch.

## nginx.conf

Idêntico ao Python (mesma topologia LB → upstreams). Não repito aqui — está em [docs Python 08](../../rinha-2026-python/docs/08-infra-docker.md).

## docker-compose.yml

```yaml
services:
  api1:
    build: { context: ., dockerfile: docker/Dockerfile }
    image: rinha-2026-go:latest
    environment:
      DATA_DIR: /data
      PORT: "8080"
    volumes:
      - ./data:/data:ro
    mem_limit: 160m
    cpus: 0.45
    networks: [rinha]
  api2: # idêntico
  nginx:
    image: nginx:1.27-alpine
    ports: ["9999:9999"]
    volumes:
      - ./docker/nginx.conf:/etc/nginx/nginx.conf:ro
    mem_limit: 30m
    cpus: 0.10
```

Decisões:

- **`mem_limit: 160m`**: gera pressão pro container caber. Funcionou folgado (uso real: 3MB).
- **`cpus: 0.45`**: deixa 0.10 pra nginx, total 1.00 ✓.
- **`volumes: ./data:/data:ro`**: dataset montado read-only. Sem persist em Go (não precisamos gravar nada).
- **`networks: rinha (bridge)`**: requisito Rinha.

## Resultados medidos

### Memória

| Container | Limite | Uso real | % usado |
|-----------|-------:|---------:|--------:|
| nginx     | 30 MB  | 4.9 MB   | 16%     |
| api1      | 160 MB | 3 MB     | 1.8%    |
| api2      | 160 MB | 3 MB     | 1.8%    |
| **Total** | **350 MB** | **~12 MB** | **3.4%** |

A folga é gigantesca. Como funciona?

### Onde está o dataset (mmap mágico)

O `vectors.bin` é 160MB no disco. Quando o Go faz `mmap`, o kernel mapeia o arquivo na memória virtual do processo — **sem cópia**.

```
              VIRTUAL                    FÍSICO (RAM)
    ┌──────────────────────┐
api1│ 0x7f.. 0x7f..+160MB  │ ─┐
    └──────────────────────┘  │
    ┌──────────────────────┐  ├─► page cache: 1 cópia de 160MB
api2│ 0x7e.. 0x7e..+160MB  │ ─┘
    └──────────────────────┘
```

Quando o Linux cgroup conta a memória do container, ele **NÃO conta page cache compartilhado** que veio de arquivo no host. Só o que está alocado anonimamente pelo processo (heap, stack, etc).

Por isso `docker stats` mostra 3MB: é só o heap Go + runtime + buffers.

Em Python isso também funciona em teoria, mas:

1. NumPy `mmap_mode='r'` cria um numpy array que é **wrapper Python**. O wrapper consome memória pelo refcount.
2. sklearn KDTree **copia** os vetores internamente — perde o benefício do mmap.
3. Imports de libs (NumPy/SciPy/sklearn) consomem ~200MB de RSS por processo, anônimos (não vêm de arquivo).

Em Go, slice `[]float32` é um struct de 24 bytes que aponta direto pra região mmap. Sem wrapper, sem cópia.

### Latência

| Métrica | Sem Docker | Com Docker (via nginx) |
|---------|-----------:|-----------------------:|
| p50     | 19.1ms     | 20.5ms                 |
| p95     | 22.1ms     | 34.0ms                 |
| p99     | 23.7ms     | 37.5ms                 |

Overhead Docker = ~14ms na p99. Composição:
- nginx forward: ~0.5ms
- network bridge: ~0.5ms
- Variabilidade de scheduler bridge: ~10-13ms (kernel agendando containers)

Pra Rinha (Mac Mini fixed), variabilidade tende a ser menor.

## Comandos

```bash
# Build
docker compose build

# Sobe
docker compose up -d

# Logs
docker compose logs -f api1

# Stats
docker stats --no-stream

# Para
docker compose down
```

## Próxima

[05-comparacao-python.md](./05-comparacao-python.md) — números lado-a-lado.
