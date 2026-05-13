# 08 — HNSW from scratch em Go puro

Implementação completa de HNSW (Hierarchical Navigable Small World) seguindo o
[paper Malkov & Yashunin 2016](https://arxiv.org/abs/1603.09320), em Go puro,
zero dependências externas. Sucessor da tentativa abandonada documentada em
[07-hnsw-tentativa.md](./07-hnsw-tentativa.md).

A diferença essencial é o **layout de memória**: em vez de `[]float32` por nó
e `map[uint32]*Node` por aresta (como `coder/hnsw` fazia, estourando 2.6GB),
usamos **CSR achatado** persistido em arquivos e mapeado via `mmap`. Runtime
RSS volta a ser quase zero porque tudo é page cache.

## Arquitetura em duas vidas

```
                  BUILD (offline, RAM tolerada)
                  ─────────────────────────────
  vectors.bin ──┐         ┌── per-node []uint32 (3M slices)
  labels.bin  ──┼─► HNSW ─┤
                │ Builder │── map[uint32][]uint32 (L>0, esparso)
                          └── achatar em CSR
                                    │
                                    ▼
                  data/hnsw/{meta,levels,layer_N_*}.bin
                                    │
                                    ▼
                  RUNTIME (container 350MB)
                  ────────────────────────
                  hnsw.Load(dir) ──► mmap todos os arquivos
                                     RSS quase zero
                                     queries lêem do page cache
```

O processo de build pode usar 1-2GB de RAM. Não rodamos build no container —
é um job CI/offline. Container só carrega via mmap.

## Estrutura de arquivos em disco

```
data/hnsw/
├── meta.bin               # magic + versão + parâmetros + N + entry + topLevel
├── levels.bin             # [N]int8 — nível de cada nó
├── layer_0_offsets.bin    # [N+1]int32 — CSR offsets
├── layer_0_edges.bin      # [edges_count]uint32 — vizinhos achatados
├── layer_1_nodes.bin      # [k1]uint32 — IDs dos nós na camada 1
├── layer_1_offsets.bin    # [k1+1]int32
├── layer_1_edges.bin      # ...
├── layer_2_nodes.bin
... (até topLevel)
```

L0 é densa (inclui todos os N nós) → omitimos o array `nodes` para economizar 12MB.
Camadas > 0 são esparsas (~1/M dos nós da camada inferior) → precisam de `nodes`
pra mapear ID global → posição.

**Tamanho real medido** para 3M × 14D com M=16, Mmax0=32 (Mmax0 é teto, heurística
poda agressivamente):

| Arquivo | Tamanho real |
|---|---:|
| levels.bin | 2.9MB |
| layer_0_offsets.bin | 12MB |
| layer_0_edges.bin | 173MB (43M arestas, ~14 grau médio) |
| layer_1_* | ~10MB |
| layer_2-5 | ~600KB |
| meta.bin | 40B |
| **total** | **197MB** |

Bem menos que os 430MB inicialmente estimados — a heurística do paper descarta muitos
candidatos redundantes, ficando ~14 vizinhos médios em vez do teto 32.

E `data/vectors.bin` + `data/labels.bin` = ~170MB mapped já existentes. Total
memória virtual mapeada ~370MB.

**RSS medido (idle pós-warm) de 1 processo single = 434MB** (touched pages).
Sob cgroup com limite 350MB o kernel evicta page cache frio — mmap continua
funcionando porque é re-lido sob demanda do disco. Em 2 instâncias com mesma
mmap, **páginas físicas são SHARED via kernel page cache** (uma cópia única
mesmo com 2 containers lendo). Cabe em 350MB no agregado, mas precisa
validação Docker real.

## Pacote `internal/hnsw/`

```
internal/hnsw/
├── hnsw.go         # tipos: HNSW, layerCSR, Builder, distâncias
├── build.go        # Insert, beam search, greedy descent
├── select.go       # heurística Algorithm 4 (diversidade direcional)
├── search.go       # Score, Decide, searchTopK runtime
├── persist.go      # Save/Load com mmap + reinterpret unsafe.Slice
├── mmap_unix.go    # syscall.Mmap (Linux/macOS)
└── hnsw_test.go    # correção em dataset sintético + round-trip
```

### Builder vs HNSW

Dois tipos pra separar contextos:

- **`Builder`** — escrita: per-node `[]uint32`, map pra camadas altas. Caro em RAM.
- **`HNSW`** — leitura: CSR achatado. Pode ser preenchido in-memory (testes) ou via mmap (runtime).

`Builder.Save(dir)` achata e escreve. `Load(dir, base)` reconstrói `HNSW` apontando
pros bytes mmap'd.

## Algoritmo de inserção (resumo)

```
Insert(node):
    L ← randomLevel()                              # exponencial via -log(u)*mL

    # 1. Greedy descent: top_level → L+1
    curr ← entry
    for layer ← top_level downto L+1:
        curr ← greedyLayer(curr, q, layer)         # 1 vizinho por passo

    # 2. De min(L, top_level) até 0: beam + heurística
    entries ← [curr]
    for layer ← min(L, top_level) downto 0:
        top ← beamSearchLayer(q, entries, ef_construction, layer)
        m ← (layer == 0 ? Mmax0 : M)
        picks ← selectNeighborsHeuristic(node, top, m)  # diversidade!
        connect node ↔ picks
        for v in picks:
            if degree(v) > m:
                prune via selectNeighborsHeuristic(v, ...)
        entries ← top

    # 3. Atualiza entry se subimos
    if L > top_level:
        entry ← node; top_level ← L
```

## Heurística do paper (Algorithm 4)

**Por que não basta "M mais próximos"?** Sem diversidade direcional, todos os
M vizinhos saem do mesmo cluster. A busca vira fácil dentro do cluster, mas
fica presa em mínimo local quando o target está fora.

Pseudocódigo:

```
picks ← []
for c em candidates_sorted_by_dist_asc:
    if any r em picks: dist(c, r) < dist(c, q):
        descarta c  # já temos vizinho mais perto de c — c é redundante
    else:
        picks.append(c)
        if |picks| == m: break
```

A intuição: se já temos um vizinho `r` MAIS PERTO de `c` do que `q` está de
`c`, então `c` já é alcançável via `r → ... → c` no grafo. Conectar `q` a `c`
diretamente é redundante. Melhor pegar o próximo candidato em direção
diferente.

Resultado verificado: em teste sintético 1000 pontos → recall@5 = **100%**.
Sem essa heurística, ~70%.

## Layout CSR — por que importa

CSR (Compressed Sparse Row) é o formato de matriz esparsa clássico:

```
offsets = [0, 3, 5, 9, ...]                  # prefix sum dos graus
edges   = [v0a, v0b, v0c, v1a, v1b, v2a, ...]
```

Vizinhos do nó `i`: `edges[offsets[i]:offsets[i+1]]`.

Vantagens vs slice-de-slices:

| | slice-de-slices | CSR |
|---|---|---|
| Alocações | N (1 por nó) | 2 (offsets + edges) |
| Header overhead | 24B × N = 72MB pra 3M | ~0 |
| Cache locality | ruim (slices em qualquer lugar) | sequencial |
| Serializável? | precisa loop manual | dump direto |
| mmap-friendly? | não (precisa rebuild) | sim |

Pra 3M × 16 vizinhos:
- Slice-de-slices: 3M × 24B header + 48M arestas × 4B = **264MB heap**, fragmentado.
- CSR: 12MB offsets + 192MB edges = **204MB contíguo**, perfeito pra mmap.

E quando vem de mmap, **nada disso é RSS** — kernel mantém em page cache,
descarta sob pressão, recarrega lazy. O processo "tem 600MB mapeados" mas
"usa 10MB de RAM física".

## `unsafe.Slice` no Load

```go
floatsPtr := (*float32)(unsafe.Pointer(&vecMem[0]))
floats := unsafe.Slice(floatsPtr, n*Dim)
```

Reinterpreta `[]byte` mmap'd como `[]float32` **sem cópia**. Idiomático em Go
moderno (1.17+). Funciona porque:

1. Escrevemos com `binary.LittleEndian.PutUint32` em todas as plataformas alvo (x86_64, arm64).
2. Float32 IEEE-754 é little-endian em x86_64 e arm64.
3. `unsafe.Slice` cria um slice cujo backing array aponta direto pro mmap.

Mesmo padrão pra `[]int32` (offsets) e `[]uint32` (edges/nodes).

## Limitações da implementação atual

| Item | Estado | Solução |
|---|---|---|
| ~~Build serial single-thread~~ | **resolvido** | `BuildParallel` em `internal/hnsw/build_parallel.go` (ver seção dedicada abaixo) |
| Sem deletion | sim | tombstone + rebuild periódico (raramente preciso) |
| `map[uint32]struct{}` no visited | sim | poderia trocar por bitset N-bits (3M/8 = 375KB) |
| Heap container/heap (interface) | sim | array fixo poderia ser mais rápido pra K pequeno |
| Sem SIMD explícito | sim | Go compilador já emite SSE/AVX na soma 14D |

Outras são otimizações de constante. Algoritmicamente o código é fiel ao paper.

## Build paralelo

O `Build` original insere os N nós serialmente — cada `Insert` muta o grafo que o
próximo `Insert` precisa ler. Em 3M nós isso roda em ~10 min em laptop comum,
deixando 23 cores ociosos.

`BuildParallel` (em `internal/hnsw/build_parallel.go`) reformula a inserção para
permitir workers concorrentes mantendo recall idêntico ao serial.

### Mudanças de modelo

1. **Níveis pré-atribuídos.** Antes de qualquer inserção, sorteamos `levels[i]`
   para todo i ∈ [0,N) e elegemos o nó de maior nível como entry. Isso elimina
   a mutação concorrente de `topLevel`/`entry` que existiria se fôssemos por
   ordem natural (cada novo nó podia se tornar entry, exigindo coordenação
   global).

2. **`b.upper` pré-populado.** O mapa por camada é construído com TODAS as chaves
   `nodeID → nil` (uma entrada por nó com level ≥ camada) antes dos workers
   iniciarem. Workers só ESCREVEM em chave existente (substitui valor) — nunca
   inserem chave nova. Isso evita rehash concorrente, que é impossível em Go map.

3. **Ordem desc por nível.** Workers consomem fila ordenada por `levels` desc.
   Nós de camada alta entram primeiro e estabilizam o grafo de navegação superior,
   reduzindo "thrashing" inicial.

### Sincronização

Dois tipos de lock:

| Lock | Cobre | Granularidade | Razão |
|---|---|---|---|
| `nodeLocks[N]` (`sync.Mutex`) | `b.layer0[node]` | por nó | leitura/escrita da slice header (24B) não-atômica |
| `upperLocks[topLevel+1]` (`sync.RWMutex`) | `b.upper[layer-1]` inteiro | por camada | map Go não é concurrent-safe; RLock pra ler, Lock pra escrever |

`upperLocks[0]` não é usado (layer 0 vai por `nodeLocks`). Camadas > 0 têm poucos
nós (~6% no L1, 0.4% no L2, ...) então contenção do lock-por-camada é desprezível.

Cada `insertParallel` faz:

```
greedy descent topLevel → L+1    (só leitura, sob lock apropriado)
beam search L..0                  (leitura sob lock)
  selectHeuristic (sem lock, só lê Base.Vectors imutável)
  writeNeighbors(self)            (lock próprio)
  pra cada pick v:
    bidirectionalAdd(v, self)    (lock de v, cobre read-modify-write inteiro)
```

Leitura sob lock copia a slice de vizinhos pra slice nova → libera o lock antes de
iterar/calcular distâncias. Alocação é O(M) ≤ 32 por leitura — barato. Evita
segurar lock durante 16+ distance calcs.

### Custo do paralelismo

Há trade-offs reais:

- **Alocações extras**: cada `readNeighborsParallel` aloca uma slice nova. O Build
  serial reutiliza a slice subjacente. Em troca, o lock fica preso por menos tempo.
- **Lock contention em entry**: no início, todos os workers tentam ler/escrever
  vizinhos do nó entry. Per-node lock serializa essas escritas. Após algumas
  inserções a contenção se espalha pelo grafo.
- **Determinismo**: para o mesmo seed, o grafo NÃO é bit-idêntico ao serial — a
  ordem das inserções concorrentes muda quais arestas vencem disputas de poda
  por heurística. O recall medido é estatisticamente idêntico.

### Validação

`TestHNSW_BuildParallel_Recall` em `internal/hnsw/hnsw_test.go` constrói o mesmo
dataset sintético com `BuildParallel(workers=4)` e exige recall@5 ≥ 0.80. O teste
passa com `-race` (zero data races detectadas):

```
$ go test -race -run TestHNSW ./internal/hnsw/ -v
=== RUN   TestHNSW_BuildAndSearch_Recall
    hnsw_test.go:118: recall@5 = 1.000 (hits=500/500)
=== RUN   TestHNSW_BuildParallel_Recall
    hnsw build parallel: N=1000 topLevel=4 entry=367 workers=4
    hnsw_test.go:206: parallel recall@5 = 1.000 (hits=500/500)
PASS
```

### Speedup medido em 3M vetores

Laptop com 24 cores lógicos, `-workers 8`:

| Métrica | Build serial | Build paralelo (8 workers) |
|---|---:|---:|
| Tempo total | ~10 min (estimado) | **1m24s** |
| topLevel | 5 | 5 |
| Tamanho em disco | 197 MB | 197 MB (idêntico) |
| Heap alloc pico | ~1.5 GB | ~512 MB |
| HNSW p50 latência (query) | 84µs | 84µs |
| HNSW p99 latência (query) | 205µs | 185µs |
| Decision agreement vs brute | 99.94% | **99.96%** |

Speedup ~7× com 8 workers (não 8× porque locks + cache contention). O heap pico
em paralelo é menor porque levels e b.upper são pré-alocados com tamanho exato
(sem realloc) e o GC tem mais espaço pra recuperar slices intermediárias entre
inserções concorrentes.

A qualidade do grafo é estatisticamente idêntica: o decision agreement contra
brute force passou 99.94% (serial) → 99.96% (paralelo), dentro do ruído de queries
amostradas. O grafo bit-a-bit difere porque a ordem das inserções concorrentes
muda quais arestas vencem disputas de poda — mas isso é exatamente o que o paper
prevê (Sec 4): pra qualquer ordem topologicamente válida, o recall converge.

### Como rodar

```bash
# default 0 = NumCPU goroutines
./bin/buildhnsw -data data -out data/hnsw -workers 0

# explicit serial (idêntico ao Build original)
./bin/buildhnsw -data data -out data/hnsw -workers 1
```

## Como rodar

### 1. Build offline do índice

```bash
./bin/buildhnsw -data data -out data/hnsw -m 16 -mmax0 32 -ef 100
```

Custo:

- Tempo: ~30-60 min em laptop (3M inserções single-thread).
- RAM pico: ~1-2GB.
- Disco resultante: ~430MB.

Esse comando roda **fora do container**, no host ou no CI. Os arquivos `data/hnsw/`
ficam pra container montar.

### 2. API com backend HNSW

```bash
KNN_BACKEND=hnsw HNSW_DIR=data/hnsw HNSW_EF_SEARCH=50 ./bin/api
```

Variáveis:

- `KNN_BACKEND=hnsw` — escolhe o backend.
- `HNSW_DIR` — diretório com o índice (default `$DATA_DIR/hnsw`).
- `HNSW_EF_SEARCH` — tamanho do beam na L0 durante busca (default 50). Aumenta recall, custa latência.

### 3. Docker

`docker-compose.yml` já vem com `KNN_BACKEND=hnsw` por padrão (override via env).
Volume `./data:/data:ro` cobre `data/hnsw/` automaticamente. Dockerfile inalterado
(imagem scratch, ~10MB).

```bash
# Stack completa:
docker compose build && docker compose up -d
```

Validação real medida (WSL2 + Docker + nginx LB + 2 instâncias + cgroup
160MB/0.45CPU cada api):

```
=== startup ===
HNSW pronto em 8ms (mmap, 197MB de arquivos)

=== memória steady (pós 70k reqs) ===
api1:    16.0 MB  /  160 MB
api2:    15.9 MB  /  160 MB
nginx:    5.2 MB  /   30 MB
─────────────────────────────
TOTAL:   37.1 MB  /  350 MB  ✓ (10.6% do limite)

=== latência (ab via nginx, c=10, 20k reqs warm) ===
p50: <1ms    p75: 1ms    p95: 1ms

=== latência (c=50, 20k reqs warm) ===
p50: 1ms     p75: 2ms    p95: 92ms   p99: 95ms

=== throughput ===
c=10:  2353 req/s
c=50:   397 req/s (limitado por 0.9 CPU total no compute)
```

O p99 ~95ms em c=50 vem do cgroup throttling (0.9 CPU dividido entre 50 reqs
concorrentes). Em hardware da Rinha sem virtualização WSL2 a latência cai.
Memória de 37MB é folga gigante — sobra >300MB pra o que precisar.

**Confirmação**: cgroup memory accounting trata mmap MAP_PRIVATE read-only
de arquivos como page cache reclamável. Pages físicas são compartilhadas
entre api1/api2 via kernel page cache (uma só cópia em RAM mesmo com 2
containers lendo). Por isso 37MB total e não 200MB+.

## Validação

### Unit tests (sintéticos)

```
TestHNSW_BuildAndSearch_Recall   PASS  recall@5=1.000 (500/500)  topLevel=4
TestHNSW_SaveLoad_RoundTrip      PASS  metadata + busca consistentes
```

Recall 100% em 1000 pontos sintéticos clusterizados.

### Benchmark em dados reais (3M vetores)

```bash
./bin/benchhnsw -data data -hnsw data/hnsw -n 5000 -ef 50 -cmp
```

Resultado (laptop comum, single-thread, 5000 queries pós-warmup):

| Backend | mean | p50 | p95 | p99 | max | throughput |
|---|---:|---:|---:|---:|---:|---:|
| brute  | 19.7ms | 19.4ms | 21.9ms | **23.3ms** | 31.4ms | 51 q/s |
| **HNSW (ef=50)** | **96µs** | **89µs** | **133µs** | **205µs** | 794µs | **10354 q/s** |

**Speedup p99: 113×**. **Throughput: 203×**.

**Decision agreement HNSW vs brute: 99.94%** (4997/5000). Os 0.06% de
divergência são casos onde o top-5 HNSW difere do brute force em 1-2 vizinhos
o suficiente pra cruzar o threshold 0.6 — recall@5 alto, accuracy de decisão
quase perfeita.

Tempo build offline: **10m23s** (3M inserções single-thread).
Tempo load mmap no startup: **7ms**.
Heap alloc steady-state: **~10MB** (puramente trabalho de busca; índice todo em mmap).

## Comparação final (Go)

| Backend | Status | p99 in-proc | Docker total | Cabe 350MB |
|---|---|---:|---:|:-:|
| brute | ✅ | 23.7ms | ~16MB | ✅ |
| kdtree | ✅ | 9.1ms | ~25MB | ✅ |
| **hnsw (mmap CSR)** | ✅ | **205µs** | **37MB** | ✅ |

HNSW é o melhor dos dois mundos: latência baixíssima E cabe em 350MB porque
todo o índice grande está em page cache shared. Encerra a série de backends Go.

## Próximos passos possíveis

- Paralelizar build com workers + mutex por camada (~10× speedup).
- Bitset visited (rouba <1MB, mais rápido que map).
- Quantização int8 dos vetores (160MB → 40MB) — mas isso é otimização independente que afetaria todos os backends.
- Persistir formato versionado pra migrações futuras (já tem `formatVer`).

Por enquanto a implementação fecha o ciclo Go completamente.
