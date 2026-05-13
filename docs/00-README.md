# Documentação — Solução Go Rinha 2026

Implementação Go da Rinha 2026. Companheira do [repo Python](https://github.com/anjogal/rinha-2026-python) — mesmo problema, foco em caber no limite **350MB / 1 CPU** que Python não cabia.

## Ordem de leitura

1. **[01-por-que-go.md](./01-por-que-go.md)** — Razões pra usar Go aqui: runtime leve, mmap shared, sem GIL.
2. **[02-estrutura-projeto.md](./02-estrutura-projeto.md)** — Layout `cmd/`, `internal/`, formato dos arquivos binários.
3. **[03-implementacao-v1-brute.md](./03-implementacao-v1-brute.md)** — Vectorizer, KNN brute force, mmap, HTTP server.
4. **[04-docker-infra.md](./04-docker-infra.md)** — Multi-stage build, imagem scratch, docker-compose.
5. **[05-comparacao-python.md](./05-comparacao-python.md)** — Benchmark direto Python vs Go, mesmas operações.
6. **[06-implementacao-v2-kdtree.md](./06-implementacao-v2-kdtree.md)** — KDTree custom em Go puro. p99 = 9.1ms.
7. **[07-hnsw-tentativa.md](./07-hnsw-tentativa.md)** — Tentativa HNSW e por que foi abandonada.

## Resultados medidos

### Sem Docker

| Stack    | p99 | RSS |
|----------|----:|----:|
| Go brute | 23.7ms | 172MB |

### Com Docker (nginx LB + 2 instâncias)

| Stack    | p99 | RSS por container | Total stack |
|----------|----:|------------------:|------------:|
| Go brute | 37ms | 3MB (mmap shared) | ~12MB |

**Comparação com Python no Docker:**

| Stack       | p99 | Total stack | Cabe 350MB? |
|-------------|----:|------------:|:-----------:|
| Python brute | 80ms | 950MB | ❌ |
| Python KDTree | 4ms | 960MB | ❌ |
| Python HNSW | <1ms | 2.1GB | ❌ |
| **Go brute** | **37ms** | **12MB** | **✅** |

## Versões planejadas

| Versão | Estratégia | Estado | p99 |
|--------|-----------|--------|----:|
| v1     | Brute force tight loop + mmap | ✅ funcionando | 23.7ms |
| v2     | KD-Tree custom Go | ✅ funcionando | **9.1ms** |
| v3     | HNSW (lib externa) | ❌ abandonado (lib não escala — ver doc 07) | - |
