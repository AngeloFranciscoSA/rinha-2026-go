// Construção paralela do grafo HNSW.
//
// A inserção concorrente exige duas mudanças de modelo em relação ao Build serial:
//
//  1) topLevel/entry são determinados UMA VEZ no início. Pré-atribuímos os níveis
//     de todos os N nós e elegemos o nó de maior nível como entry. Isso elimina
//     a necessidade de mutar topLevel/entry durante a inserção concorrente (que
//     exigiria coordenação global).
//
//  2) b.upper (mapa por camada) é pré-populado com todas as chaves vazias para
//     evitar rehash concorrente. O write em chave existente é seguro sob mutex
//     por camada; map rehash não.
//
// Sincronização:
//
//   - nodeLocks[node] — sync.Mutex protege b.layer0[node] (read+write).
//     Como a slice header é 24 bytes não-atômica, leitura E escrita devem
//     estar sob lock.
//   - upperLocks[layer] — sync.RWMutex protege b.upper[layer-1] inteira. RLock
//     durante leituras de vizinhos (beam search), Lock durante escritas
//     (setNeighbors). Camadas L>0 têm poucos nós então contenção é pequena.
//
// Speedup esperado em laptop 8 cores: build serial ~10min → paralelo ~1.5-2min.

package hnsw

import (
	"container/heap"
	"log"
	"math"
	"math/rand"
	"runtime"
	"sort"
	"sync"
	"sync/atomic"

	"github.com/anjogal/rinha-2026-go/internal/knn"
)

// BuildParallel materializa o grafo em paralelo com `workers` goroutines.
//
// workers <= 0 usa runtime.NumCPU(). workers == 1 também funciona (não tem
// vantagem sobre Build serial, mas comportamento é idêntico).
//
// Pré-condição: base já carregado (knn.Index). O seed determina os níveis
// (e portanto o entry-point) — diferentes seeds geram grafos diferentes.
func BuildParallel(base *knn.Index, M, Mmax0, efConstruction int, seed int64, workers int) *Builder {
	if workers <= 0 {
		workers = runtime.NumCPU()
	}
	if M == 0 {
		M = DefaultM
	}
	if Mmax0 == 0 {
		Mmax0 = DefaultMmax0
	}
	if efConstruction == 0 {
		efConstruction = DefaultEfConstruction
	}
	b := &Builder{
		M:              M,
		Mmax0:          Mmax0,
		EfConstruction: efConstruction,
		mL:             1.0 / math.Log(float64(M)),
		base:           base,
		topLevel:       -1,
		rng:            rand.New(rand.NewSource(seed)),
	}
	N := base.N

	// 1) Pré-atribui níveis serialmente. Acha nó com maior nível → entry.
	levels := make([]int8, N)
	var maxLevel int8 = -1
	var maxNode uint32
	for i := 0; i < N; i++ {
		L := b.randomLevel()
		levels[i] = L
		if L > maxLevel {
			maxLevel = L
			maxNode = uint32(i)
		}
	}
	b.levels = levels
	b.layer0 = make([][]uint32, N)
	b.entry = maxNode
	b.topLevel = maxLevel

	// 2) Pré-aloca b.upper a tamanho final + pré-popula chaves (valor nil =
	// "nó pertence à camada mas ainda sem arestas"). Sem rehash concorrente.
	if maxLevel > 0 {
		b.upper = make([]map[uint32][]uint32, maxLevel)
		// Conta nós por camada para sizing.
		countPerLayer := make([]int, maxLevel+1)
		for i := 0; i < N; i++ {
			for l := int8(1); l <= levels[i]; l++ {
				countPerLayer[l]++
			}
		}
		for l := int8(1); l <= maxLevel; l++ {
			b.upper[l-1] = make(map[uint32][]uint32, countPerLayer[l])
		}
		for i := 0; i < N; i++ {
			for l := int8(1); l <= levels[i]; l++ {
				b.upper[l-1][uint32(i)] = nil
			}
		}
	}

	log.Printf("hnsw build parallel: N=%d topLevel=%d entry=%d workers=%d",
		N, maxLevel, maxNode, workers)

	// 3) Locks.
	nodeLocks := make([]sync.Mutex, N)
	upperLocks := make([]sync.RWMutex, int(maxLevel)+1) // índice 0 não usado

	// 4) Ordena por nível desc — nós altos primeiro estabilizam a navegação.
	order := make([]uint32, 0, N-1)
	for i := uint32(0); i < uint32(N); i++ {
		if i != maxNode {
			order = append(order, i)
		}
	}
	sort.Slice(order, func(i, j int) bool { return levels[order[i]] > levels[order[j]] })

	// 5) Pipeline de workers.
	queue := make(chan uint32, workers*8)
	var done atomic.Int64
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for node := range queue {
				b.insertParallel(node, nodeLocks, upperLocks)
				c := done.Add(1)
				if c%50_000 == 0 {
					log.Printf("hnsw build: %d/%d (%.1f%%)",
						c, N-1, 100*float64(c)/float64(N-1))
				}
			}
		}()
	}
	for _, n := range order {
		queue <- n
	}
	close(queue)
	wg.Wait()

	log.Printf("hnsw build parallel: %d/%d (100.0%%)  topLevel=%d",
		N-1, N-1, b.topLevel)
	return b
}

// insertParallel é o equivalente thread-safe de Insert. Pré-condição:
// b.levels, b.entry, b.topLevel já fixados (read-only durante esta fase).
func (b *Builder) insertParallel(node uint32, nodeLocks []sync.Mutex, upperLocks []sync.RWMutex) {
	L := b.levels[node]
	q := b.vectorOf(node)

	entry := b.entry
	topLevel := b.topLevel

	// 1) Greedy descent topLevel → L+1.
	curr := entry
	currD := b.dist2(curr, &q)
	for l := topLevel; l > L; l-- {
		curr, currD = b.greedyLayerParallel(curr, currD, &q, l, nodeLocks, upperLocks)
	}

	// 2) Beam search min(L,topLevel)..0, conexões bidirecionais.
	startLayer := L
	if startLayer > topLevel {
		startLayer = topLevel
	}
	entryPoints := []candidate{{node: curr, dist: currD}}

	for l := startLayer; l >= 0; l-- {
		top := b.beamSearchLayerParallel(&q, entryPoints, b.EfConstruction, l, nodeLocks, upperLocks)

		m := b.M
		if l == 0 {
			m = b.Mmax0
		}
		picks := b.selectNeighborsHeuristic(node, top, m, false)

		// Escreve vizinhos do próprio nó.
		newNbrs := make([]uint32, len(picks))
		copy(newNbrs, picks)
		b.writeNeighborsParallel(node, l, newNbrs, nodeLocks, upperLocks)

		// Bidirecional: adiciona node a cada pick, re-poda se passar do limite.
		limit := b.M
		if l == 0 {
			limit = b.Mmax0
		}
		for _, v := range picks {
			b.bidirectionalAddParallel(v, node, l, limit, nodeLocks, upperLocks)
		}
		entryPoints = top
	}
}

// readNeighborsParallel devolve cópia da slice de vizinhos sob lock apropriado.
// Cópia é necessária pra liberar o lock antes de iterar; alocação é O(M).
func (b *Builder) readNeighborsParallel(node uint32, layer int8, nodeLocks []sync.Mutex, upperLocks []sync.RWMutex) []uint32 {
	if layer == 0 {
		nodeLocks[node].Lock()
		nbrs := b.layer0[node]
		out := make([]uint32, len(nbrs))
		copy(out, nbrs)
		nodeLocks[node].Unlock()
		return out
	}
	upperLocks[layer].RLock()
	nbrs := b.upper[layer-1][node]
	out := make([]uint32, len(nbrs))
	copy(out, nbrs)
	upperLocks[layer].RUnlock()
	return out
}

// writeNeighborsParallel substitui slice de vizinhos sob lock.
func (b *Builder) writeNeighborsParallel(node uint32, layer int8, nbrs []uint32, nodeLocks []sync.Mutex, upperLocks []sync.RWMutex) {
	if layer == 0 {
		nodeLocks[node].Lock()
		b.layer0[node] = nbrs
		nodeLocks[node].Unlock()
		return
	}
	upperLocks[layer].Lock()
	b.upper[layer-1][node] = nbrs
	upperLocks[layer].Unlock()
}

// bidirectionalAddParallel adiciona `node` à lista de vizinhos de `v` na camada `l`.
// Se ultrapassar o limite, re-aplica heurística pra escolher quais manter.
// Tudo sob lock único de v (L0) ou da camada inteira (L>0).
func (b *Builder) bidirectionalAddParallel(v, node uint32, l int8, limit int, nodeLocks []sync.Mutex, upperLocks []sync.RWMutex) {
	if l == 0 {
		nodeLocks[v].Lock()
		defer nodeLocks[v].Unlock()
		vNbrs := b.layer0[v]
		newList := make([]uint32, len(vNbrs)+1)
		copy(newList, vNbrs)
		newList[len(vNbrs)] = node
		if len(newList) > limit {
			newList = b.reHeuristic(v, newList, limit)
		}
		b.layer0[v] = newList
		return
	}
	upperLocks[l].Lock()
	defer upperLocks[l].Unlock()
	vNbrs := b.upper[l-1][v]
	newList := make([]uint32, len(vNbrs)+1)
	copy(newList, vNbrs)
	newList[len(vNbrs)] = node
	if len(newList) > limit {
		newList = b.reHeuristic(v, newList, limit)
	}
	b.upper[l-1][v] = newList
}

// reHeuristic aplica selectNeighborsHeuristic com o nó dono como referência.
// Usa distância de cada vizinho até o próprio v.
func (b *Builder) reHeuristic(owner uint32, nbrs []uint32, limit int) []uint32 {
	cands := make([]candidate, 0, len(nbrs))
	for _, n := range nbrs {
		cands = append(cands, candidate{node: n, dist: b.distNN(owner, n)})
	}
	return b.selectNeighborsHeuristic(owner, cands, limit, true)
}

// greedyLayerParallel = greedyLayer com leituras locked.
func (b *Builder) greedyLayerParallel(from uint32, fromD float32, q *[Dim]float32, layer int8, nodeLocks []sync.Mutex, upperLocks []sync.RWMutex) (uint32, float32) {
	curr := from
	currD := fromD
	for {
		nbrs := b.readNeighborsParallel(curr, layer, nodeLocks, upperLocks)
		bestNode := curr
		bestD := currD
		for _, v := range nbrs {
			d := b.dist2(v, q)
			if d < bestD {
				bestD = d
				bestNode = v
			}
		}
		if bestNode == curr {
			return curr, currD
		}
		curr = bestNode
		currD = bestD
	}
}

// beamSearchLayerParallel = beamSearchLayer com leituras locked.
func (b *Builder) beamSearchLayerParallel(q *[Dim]float32, entries []candidate, ef int, layer int8, nodeLocks []sync.Mutex, upperLocks []sync.RWMutex) []candidate {
	visited := make(map[uint32]struct{}, ef*2)
	var cands minHeap
	var top maxHeap

	for _, e := range entries {
		visited[e.node] = struct{}{}
		heap.Push(&cands, e)
		heap.Push(&top, e)
	}
	for top.Len() > ef {
		heap.Pop(&top)
	}

	for cands.Len() > 0 {
		c := heap.Pop(&cands).(candidate)
		worst := top[0].dist
		if c.dist > worst && top.Len() >= ef {
			break
		}
		nbrs := b.readNeighborsParallel(c.node, layer, nodeLocks, upperLocks)
		for _, v := range nbrs {
			if _, seen := visited[v]; seen {
				continue
			}
			visited[v] = struct{}{}
			d := b.dist2(v, q)
			worst = top[0].dist
			if top.Len() < ef || d < worst {
				heap.Push(&cands, candidate{node: v, dist: d})
				heap.Push(&top, candidate{node: v, dist: d})
				if top.Len() > ef {
					heap.Pop(&top)
				}
			}
		}
	}

	out := make([]candidate, top.Len())
	for i := len(out) - 1; i >= 0; i-- {
		out[i] = heap.Pop(&top).(candidate)
	}
	return out
}
