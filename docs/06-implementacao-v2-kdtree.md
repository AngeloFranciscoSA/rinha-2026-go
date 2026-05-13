# 06 — Implementação v2: KDTree custom

Árvore espacial **exata** em Go puro, escrita do zero. Sem deps externas.

## Resultado medido

| Métrica   | v1 brute Go | v2 KDTree Go |
|-----------|------------:|-------------:|
| accuracy  | 100%        | 100%         |
| p50       | 19.1ms      | **0.58ms**   |
| p95       | 22.1ms      | 2.05ms       |
| p99       | 23.7ms      | **9.10ms**   |
| RSS       | 172MB       | 212MB        |

**p50 caiu 33×**, mas **p99 caiu apenas 2.6×**. Por quê?

A árvore poda muito bem casos "fáceis" (vetores em clusters reconhecíveis) — esses ficam <1ms. Mas casos "difíceis" (fronteiras entre clusters, vetores em regiões esparsas) precisam visitar muitos subárvores → p99 mais alto.

Compare com Python sklearn KDTree: p99=2.97ms. sklearn é **C++ compilado** com loops vetorizados via OpenMP. Nossa implementação Go é pura e simples. **Trade-off educacional**: 3× mais lento em p99, mas você lê todo o código sem dep externa.

## Estrutura

### `kdNode`

```go
type kdNode struct {
    axis     uint8   // dimensão de split (0..13)
    leaf     bool
    split    float32 // valor do hiperplano
    leftIdx  int32   // índice no slice nodes
    rightIdx int32
    lo, hi   int32   // range em order[]
}
```

Layout achatado: nós ficam num **slice** `[]kdNode`, não numa árvore de ponteiros. Filhos são referenciados por **índice** (`int32`).

Vantagens:

- **Cache-friendly**: nós adjacentes ficam próximos em memória.
- **Sem fragmentação**: 1 alocação contígua vs N pequenas.
- **Serializável**: poderia salvar e carregar com mmap (não fazemos aqui).

### `KDTreeIndex`

```go
type KDTreeIndex struct {
    base  *Index   // vetores + labels (mmap)
    nodes []kdNode // estrutura da árvore
    order []int32  // permutação: order[i] = índice original
    root  int32
}
```

`order` é a chave: cada folha referencia um **range** `order[lo:hi]`. Os pontos dentro daquela folha estão nos índices `order[lo], order[lo+1], ..., order[hi-1]` do `base.Vectors` original.

Por que não copiar os vetores pra dentro da folha? Pra **manter o mmap shared** — vetores ainda vivem no `base.Vectors` (mmap), folha só guarda **ponteiros (índices)**.

## Construção

```go
func (t *KDTreeIndex) build(lo, hi int32) int32 {
    idx := int32(len(t.nodes))
    t.nodes = append(t.nodes, kdNode{})

    count := hi - lo
    if count <= leafSize {  // leafSize = 40
        t.nodes[idx] = kdNode{leaf: true, ...}
        return idx
    }

    // 1. Escolhe dimensão de maior variância
    bestAxis := uint8(0)
    bestVar := float32(-1)
    for ax := uint8(0); ax < Dim; ax++ {
        // calcula variância de order[lo:hi] na dim ax
        ...
    }

    // 2. Ordena order[lo:hi] por essa dimensão
    sort.Slice(sub, func(a, b int) bool { ... })

    // 3. Mediana = ponto de split
    mid := lo + count/2
    splitVal := ...

    // 4. Recursão nos dois lados
    leftChild := t.build(lo, mid)
    rightChild := t.build(mid, hi)

    t.nodes[idx] = kdNode{axis: bestAxis, split: splitVal, ...}
    return idx
}
```

### Por que dimensão de maior variância?

A poda só funciona se o hiperplano **divide bem** os pontos. Dim de baixa variância (quase todos os pontos com mesmo valor naquela dim) deixaria os filhos quase iguais à raiz → poda inútil.

Cálculo de variância em uma passada:

```go
mean = E[X] = sum / n
var  = E[X²] - mean²
```

### Por que `sort.Slice` em vez de `nth_element`?

`nth_element` (em C++) coloca o elemento da mediana no lugar certo em **O(N)** (quickselect), sem ordenar o resto. Go stdlib não tem isso pronto.

`sort.Slice` é O(N log N). Pra `N=3M / 2^profundidade`, o overhead é aceitável (~3-5s totais). Implementar quickselect manual seria upgrade óbvio.

### Cuidado com realloc

```go
idx := int32(len(t.nodes))
t.nodes = append(t.nodes, kdNode{})
// ... build recursivo ...
t.nodes[idx] = kdNode{...} // ATENÇÃO
```

O `append` recursivo pode **realocar** o slice subjacente quando passa da capacidade. Por isso usamos **índice** (`idx`), não **ponteiro** (`&t.nodes[idx]`). Slice subjacente pode mudar; o índice continua válido.

## Busca top-K

```go
type kdTopK struct {
    dist [K]float32
    idx  [K]int32
}
```

Array fixo K=5, alocado na stack. Sem heap dinâmico.

```go
func (t *KDTreeIndex) query(nodeIdx int32, q [Dim]float32, top *kdTopK) {
    node := &t.nodes[nodeIdx]

    if node.leaf {
        // Brute force sobre os pontos da folha
        for i := node.lo; i < node.hi; i++ {
            orig := int(t.order[i])
            // calcula dist²
            top.add(dist, int32(orig))
        }
        return
    }

    // Decide near/far baseado em q[node.axis] vs node.split
    diff := q[node.axis] - node.split
    var near, far int32
    if diff < 0 {
        near, far = node.leftIdx, node.rightIdx
    } else {
        near, far = node.rightIdx, node.leftIdx
    }

    t.query(near, q, top)

    // Poda: só visita far se hipersfera dos K atuais cruza o hiperplano
    if diff*diff < top.maxDist() {
        t.query(far, q, top)
    }
}
```

### Critério de poda

A esfera centrada em `q` com raio `r = top.maxDist()` (maior distância no top atual) **cruza o hiperplano** `x[axis] = split` ⟺ `|q[axis] - split| < r`.

Trabalhamos com distância **ao quadrado** em todo lugar pra evitar `sqrt`. Logo o critério vira:

```go
diff*diff < top.maxDist()
```

(ambos são quadrados de distância — comparação preserva ordem).

### Recursão vs iterativo

Em Go, recursão é OK pra profundidade baixa (~17 níveis). Stack overhead minúsculo. Iterativo com pilha manual daria pequeno ganho marginal — não vale a complexidade.

## Memória

Estimativa pra 3M vetores, leafSize=40:

```
order[]:        3M × 4 bytes              = 12 MB
nodes[]:        (3M/40 × 2) × ~24 bytes   = ~3.6 MB
                                            ─────
                                            ~16 MB extra
base mmap:                                 160 MB (shared)
TOTAL por processo:                       ~176 MB
```

Medido: **212MB**. Diferença ~36MB é Go runtime + buffers.

## Como rodar

```bash
KNN_BACKEND=kdtree PORT=9999 ./bin/api
```

Logs:

```
carregando índice de data...
dataset carregado: 3000000 vetores
construindo KDTree (pode demorar ~5-10s)...
KDTree pronto em 7.834s
listen :9999
```

## O que poderia melhorar

| Otim | Ganho esperado | Custo de implementação |
|------|----------------|------------------------|
| quickselect (O(N) em vez de O(N log N) na construção) | -50% build time | médio |
| SIMD intrinsics via `golang.org/x/sys/cpu` | -20% p99 | alto |
| Folhas com vetores **copiados** (cache mais quente) | -30% p99 | duplica RAM |
| Persistir árvore em disco + load mmap | startup 7s → 0.5s | médio |

Pra Rinha (1 CPU), saturar p99 < 1ms exigiria persistir + SIMD ou trocar pra HNSW.

## Próxima

[07-hnsw-tentativa.md](./07-hnsw-tentativa.md) — por que tentamos HNSW Go e desistimos.
