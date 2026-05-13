# 05 — Comparação Python vs Go

Mesmo problema, mesmas regras, dois caminhos. Esse documento resume os números.

## Setup idêntico

- Dataset: 3M vetores 14D, mesmo arquivo (`references.json.gz`).
- API: POST `/fraud-score`, GET `/ready` na porta 9999.
- Bench: 500 requests sequenciais do `test/test-data.json` da Rinha.
- Hardware: WSL2 / Linux x86_64.

## Latência

### Sem Docker (medido direto na máquina)

| Stack              | p50    | p95    | p99    | accuracy |
|--------------------|-------:|-------:|-------:|---------:|
| Python brute       | 82ms   | 90ms   | **112ms** | 100%  |
| Python KDTree      | 1.26ms | 2.44ms | **2.97ms**| 100%  |
| Python HNSW        | 0.39ms | 0.53ms | **0.71ms**| 99.60% |
| **Go brute**       | 19.1ms | 22.1ms | **23.7ms**| 100%  |

### Com Docker (via nginx LB + 2 instâncias)

| Stack              | p99    | accuracy |
|--------------------|-------:|---------:|
| Python brute       | 80ms   | 100%     |
| Python KDTree      | 4ms    | 100%     |
| Python HNSW        | <1ms*  | 99.6%    |
| **Go brute**       | 37ms   | 100%     |

\* Python HNSW no Docker estourou memória repetidamente, números aproximados de testes parciais.

## Memória total da stack (nginx + 2 APIs)

| Stack              | Uso real | Cabe em 350MB? |
|--------------------|---------:|:---------------:|
| Python brute       | ~545MB   | ❌              |
| Python KDTree      | ~960MB   | ❌              |
| Python HNSW M=8    | ~2.1GB   | ❌              |
| **Go brute**       | **~12MB** | **✅**         |

## Tamanho da imagem Docker

| Stack    | Tamanho |
|----------|--------:|
| Python   | ~280 MB (python:3.12-slim + libs) |
| Go       | **~10 MB** (scratch + binário stripped) |

## Tempo de build

| Stack    | Cold | Cached |
|----------|-----:|-------:|
| Python   | ~80s | ~5s    |
| Go       | ~25s | ~3s    |

## Tempo de startup (até `/ready` retornar 200)

| Stack              | Tempo  |
|--------------------|-------:|
| Python brute (mmap NumPy) | ~3s    |
| Python KDTree (build árvore) | ~15s |
| Python HNSW (build grafo) | ~45s |
| **Go brute (mmap)**| **<100ms** |

## Lines of code (LOC)

```
Python (sem docs/notebooks):
  app/vectorizer.py     ~75 lines
  app/knn.py            ~55 lines
  app/knn_kdtree.py     ~30 lines
  app/knn_hnsw.py       ~65 lines
  app/main.py           ~55 lines
  scripts/preprocess.py ~50 lines
  ─────────────────────────────────
  TOTAL                 ~330 lines

Go (sem docs):
  cmd/preprocess/main.go    ~110 lines
  cmd/api/main.go           ~95 lines
  internal/vec/vectorize.go ~115 lines
  internal/knn/loader.go    ~85 lines
  internal/knn/mmap_unix.go ~20 lines
  internal/knn/brute.go     ~75 lines
  ─────────────────────────────────
  TOTAL                     ~500 lines
```

Go: ~50% mais código. Custo da verbosidade tipada e implementação manual de coisas que Python pega via lib (HNSW, parse JSON, etc).

## Pontuação Rinha estimada

`score_p99 = 1000 × log10(1000 / p99_ms)`, saturando em 3000 quando `p99 ≤ 1ms`.

| Stack              | p99   | score p99 estimado | viabilidade real |
|--------------------|------:|---------------------:|------------------|
| Python brute       | 112ms | +950                 | NÃO cabe         |
| Python KDTree      | 3ms   | +2525                | NÃO cabe         |
| Python HNSW        | 0.71ms| +3000 (sat)          | NÃO cabe         |
| **Go brute**       | 37ms  | **+1430**            | **cabe ✅**      |
| Go KDTree (proj)   | ~5ms  | +2300                | cabe             |
| Go HNSW (proj)     | ~1ms  | +3000 (sat)          | cabe             |

## Tradeoffs resumidos

### Python ganha em
- Velocidade de desenvolvimento (interativo, REPL, Jupyter).
- Ecossistema científico (sklearn, hnswlib, numpy).
- Sintaxe concisa.
- Iteração rápida (sem build).

### Go ganha em
- Memória (40× menos por processo).
- Startup (50× mais rápido).
- Tamanho de container (28× menor).
- Determinismo (sem GIL, GC tuneável).
- Distribuição (binário único, scratch image).

## Para essa Rinha específica

- **Aprender vector search**: Python wins. Notebooks Jupyter, sklearn, plot fácil.
- **Submeter Rinha real (350MB)**: Go wins. É o único que cabe.

## Próximas otimizações (Go)

Em ordem de retorno esperado:

1. **KD-Tree custom em Go** — p99 ~5ms. Folga gigante de RAM permite manter `Vectors` no array + estruturar a árvore por cima.
2. **HNSW** — usando github.com/coder/hnsw ou github.com/blevesearch/zapx. p99 <1ms.
3. **SIMD explícito** — `golang.org/x/sys/cpu` + `unsafe` pra usar AVX2. Marginal pra 14d.
4. **Goroutines paralelas em uma query** — dividir os 3M vetores em N chunks, calcular em paralelo. Útil só se tiver >1 CPU.

Pra Rinha (1 CPU), v1 brute já satura ~1430 pontos. v2 ou v3 saturariam em +3000. Não vale gastar muito tempo nas otimizações Go pra ganhar marginal — accuracy 100% é o que vai diferenciar.

## Conclusão didática

Você fez Python primeiro, viu **as ideias** (KNN, KDTree, HNSW, mmap). Agora em Go vê **as mesmas ideias em uma camada mais próxima do hardware**: structs alocadas, ponteiros explícitos, mmap direto via syscall.

A diferença não é "qual é melhor". É "Python ensina o problema, Go ensina o sistema".
