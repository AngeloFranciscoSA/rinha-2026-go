# 07 — HNSW Go: tentativa que falhou

Documentação honesta de algo que **não funcionou**. Decidi por v2 KDTree como entregável final em Go. Esse doc explica por quê.

## A intenção

Em Python, HNSW (via `hnswlib`) deu p99 = 0.71ms e accuracy 99.6%. Saturou o `score_p99` da Rinha em +3000. Replicar em Go pareceu o caminho natural pra fechar a v3.

## A tentativa

Bibliotecas HNSW em Go disponíveis:

- **`github.com/coder/hnsw`** — pure Go, mais ativa, ~700 stars.
- **`github.com/Bithack/go-hnsw`** — antiga, sem manutenção desde 2019.
- **`github.com/SiddhartHans/hnsw-go`** — pouco usada.

Optei por `coder/hnsw`. Implementei:

```go
g := hnsw.NewGraph[uint32]()
g.M = 12
g.EfSearch = 50
g.Distance = hnsw.EuclideanDistance

for i := 0; i < base.N; i++ {
    vec := make([]float32, Dim)
    copy(vec, base.Vectors[i*Dim:(i+1)*Dim])
    g.Add(hnsw.MakeNode(uint32(i), vec))
}
```

## O problema

Build do índice **consumiu >2.6GB** de RSS e ainda não terminou após 3 minutos. Tive que matar o processo.

Por quê:

1. **Cada Add aloca novo `[]float32`**. 3 milhões de slices pequenos = pressão imensa no allocator Go + fragmentação heap.
2. **`hnsw.MakeNode` cria uma struct com slice + metadata** que vão pro heap.
3. **Internamente a lib mantém map[uint32]*Node** com 3M entries — overhead enorme em Go por causa de map buckets.
4. **A lib não tem otimização para batch insert** ou pré-alocação.

A lib parece projetada para datasets pequenos a médios (10k-100k), não 3M.

## O caminho não percorrido

Alternativas pra fazer HNSW Go funcionar:

### A. Implementar HNSW from scratch

Layout achatado tipo o nosso KDTree:

```go
type HNSWGraph struct {
    levels []int8        // nível de cada nó
    edges  [][]uint32    // arestas por nó por camada (achatadas)
    base   *Index        // vetores via mmap
}
```

- **Esforço**: ~500-1000 linhas Go, requer entender HNSW profundamente.
- **Tempo**: 2-3 dias de trabalho focado.
- **Resultado esperado**: similar ao Python HNSW.

Fora do escopo de "estudo + comparação". Talvez próximo capítulo.

### B. Usar FAISS via CGO

`github.com/DataIntelligenceCrew/go-faiss` faz binding para FAISS C++.

- **Pros**: maduro, escala.
- **Cons**: precisa libfaiss instalada no container → imagem grande, perde a vantagem do scratch.

### C. Usar Annoy (Spotify) via binding

Mesmo problema da FAISS: depende de lib nativa. Imagem ficaria pesada.

### D. Aceitar v2 KDTree como teto

KDTree custom Go já dá p99 = 9.1ms com accuracy 100%, cabendo em 350MB. Para a Rinha de **estudo** (não competição agressiva) isso é satisfatório.

**Escolhi D**.

## Comparação final ajustada

Score Rinha estimado por versão:

| Stack | p99 medido | Score p99 | Cabe 350MB? |
|---|---:|---:|:-:|
| Python brute | 112ms | +950 | ❌ |
| Python KDTree | 3ms | +2525 | ❌ |
| Python HNSW | 0.71ms | **+3000 (sat)** | ❌ |
| Go brute | 23.7ms | +1625 | ✅ |
| **Go KDTree** | **9.1ms** | **+2040** | **✅** |

Go KDTree é o **melhor backend que ainda cabe**. Python HNSW tem score teórico maior mas é inutil em prática (estoura RAM).

## Lições aprendidas

1. **Lib popular ≠ lib que escala**. `coder/hnsw` brilha em 100k items, falha em 3M.
2. **Allocator Go penaliza N pequenas alocações**. Mesmo problema em Python com objetos, mas Go esconde menos.
3. **`unsafe.Slice` + array plano > slice de slices**. Layout achatado é sempre melhor pra hot path.
4. **Documentar fracassos é importante**. Pra que ninguém (incluindo você daqui 6 meses) refaça a mesma tentativa.

## Próximos passos (se algum dia voltar nisso)

- Implementar HNSW custom seguindo paper Malkov & Yashunin (2016).
- Ou trocar pra estratégia diferente: **IVF (Inverted File)** via k-means. Mais simples que HNSW, escala melhor que KDTree.
- Ou usar pgvector via container separado (vale RAM?).

Por enquanto, KDTree fecha o ciclo Go.

## Estado final dos backends Go

| Backend | Status |
|---|---|
| brute | ✅ funcional, baseline |
| kdtree | ✅ funcional, **recomendado** |
| hnsw | ❌ tentativa abandonada (lib não escala) |
