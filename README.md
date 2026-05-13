# Rinha de Backend 2026 — Solução Go (estudo)

Implementação Go da [Rinha de Backend 2026](https://github.com/zanfranceschi/rinha-de-backend-2026). Companheira do repo Python — mesmo problema, foco em **caber no limite 350MB / 1 CPU** que Python não conseguiu.

## Decisões de design

| Aspecto | Por quê |
|--------|---------|
| `net/http` stdlib | Performance suficiente, zero dep externa, baixa RAM |
| `encoding/json` stdlib | Suficiente pra payloads de 200 bytes; troca por jsoniter se gargalo |
| Dataset em formato binário próprio (`vectors.bin`) | Layout denso `float32`. Mapeável via mmap entre processos |
| `mmap` via `golang.org/x/exp/mmap` | Compartilha o mesmo arquivo entre instâncias (page cache do kernel) |
| Brute force inicial | Baseline com p99 esperado de ~5-15ms (Go é mais rápido que Python puro) |
| KD-Tree manual (v2) | Aprender estrutura sem dependência externa |
| HNSW via lib externa (v3) | Comparação com Python |

## Estrutura

```
cmd/
  preprocess/      # converte references.json.gz → vectors.bin + labels.bin
  api/             # servidor HTTP
internal/
  vec/             # vectorize payload → [14]float32
  knn/             # brute, kdtree, hnsw
  server/          # handlers HTTP, routing
docker/
  Dockerfile
  nginx.conf
docs/              # documentação em PT
data/              # vectors.bin, labels.bin (gitignore)
docker-compose.yml
```

## Versões planejadas

| Versão | Estratégia | Esperado |
|---|---|---|
| v1 | Brute force tight loop + mmap | p99 ~10ms, cabe 350MB |
| v2 | KD-Tree custom | p99 ~2ms |
| v3 | HNSW (lib externa) | p99 <1ms |

## Setup

```bash
# Instalar Go 1.23+
# Build:
go build -o bin/preprocess ./cmd/preprocess
go build -o bin/api ./cmd/api

# Preprocessar dataset (1 vez):
./bin/preprocess /caminho/references.json.gz

# Rodar API:
./bin/api
```
