// Algoritmo de inserção HNSW (Algorithm 1 do paper).
//
// 1. Sorteia nível L do novo nó.
// 2. Desce do entry point até L+1 com busca gulosa (1 vizinho/passo).
// 3. De L até 0, faz beam search (ef_construction), conecta aos M melhores
//    via heurística (Algorithm 4). Mantém arestas bidirecionais e poda
//    nós vizinhos que ultrapassaram o grau máximo.
// 4. Se L > top_level, vira novo entry point.

package hnsw

import (
	"container/heap"
	"log"

	"github.com/anjogal/rinha-2026-go/internal/knn"
)

// Insert adiciona um novo nó (índice no Base) ao grafo.
//
// Pré-requisito: o vetor já está no Base.Vectors. O Builder só toca em
// estruturas de grafo (níveis + arestas).
//
// Custo: O(M * ef * log N) por inserção. Pra 3M nós o build serial leva
// ~30-60 min em laptop comum.
func (b *Builder) Insert(node uint32) {
	if int(node) != len(b.layer0) {
		log.Fatalf("hnsw.Insert: node IDs precisam ser sequenciais 0..N-1; recebido %d, esperado %d", node, len(b.layer0))
	}
	L := b.randomLevel()
	b.levels = append(b.levels, L)
	b.layer0 = append(b.layer0, nil)

	q := b.vectorOf(node)

	// Primeiro nó: vira entry, sem arestas.
	if b.topLevel == -1 {
		b.entry = node
		b.topLevel = L
		b.setNeighbors(node, 0, []uint32{})
		for l := int8(1); l <= L; l++ {
			b.setNeighbors(node, l, []uint32{})
		}
		return
	}

	// 1) Greedy descent top_level → L+1 (camadas onde o novo nó NÃO existe).
	curr := b.entry
	currD := b.dist2(curr, &q)
	for l := b.topLevel; l > L; l-- {
		curr, currD = b.greedyLayer(curr, currD, &q, l)
	}

	// 2) De min(L, top_level) até 0: beam search + select heuristic.
	startLayer := L
	if startLayer > b.topLevel {
		startLayer = b.topLevel
	}

	// Inicializa lista de "entry points" para o beam: começa com o curr atual.
	entryPoints := []candidate{{node: curr, dist: currD}}

	for l := startLayer; l >= 0; l-- {
		top := b.beamSearchLayer(&q, entryPoints, b.EfConstruction, l)

		m := b.M
		if l == 0 {
			m = b.Mmax0
		}

		picks := b.selectNeighborsHeuristic(node, top, m, false)

		// Cria entrada nesta camada pro novo nó.
		newNbrs := make([]uint32, len(picks))
		copy(newNbrs, picks)
		b.setNeighbors(node, l, newNbrs)

		// Arestas bidirecionais.
		for _, v := range picks {
			vNbrs := b.neighborsBuild(v, l)
			vNbrs = append(vNbrs, node)

			limit := b.M
			if l == 0 {
				limit = b.Mmax0
			}
			if len(vNbrs) > limit {
				// Reaplica heurística sobre os vizinhos de v (do ponto de vista de v).
				candList := make([]candidate, 0, len(vNbrs))
				for _, n := range vNbrs {
					candList = append(candList, candidate{node: n, dist: b.distNN(v, n)})
				}
				kept := b.selectNeighborsHeuristic(v, candList, limit, true)
				vNbrs = kept
			}
			b.setNeighbors(v, l, vNbrs)
		}

		// Para a próxima camada (inferior), usa o top atual como entry points.
		entryPoints = top
	}

	// 3) Atualiza entry point se subimos.
	// Importante: cria entries vazias para o novo nó nas camadas
	// (topLevel+1 .. L), senão b.upper fica curto e Save crasha.
	if L > b.topLevel {
		for l := b.topLevel + 1; l <= L; l++ {
			b.setNeighbors(node, l, []uint32{})
		}
		b.entry = node
		b.topLevel = L
	}
}

// candidate é par (nó, distância²) usado em filas durante busca.
type candidate struct {
	node uint32
	dist float32
}

// minHeap por distância (menor primeiro).
type minHeap []candidate

func (h minHeap) Len() int            { return len(h) }
func (h minHeap) Less(i, j int) bool  { return h[i].dist < h[j].dist }
func (h minHeap) Swap(i, j int)       { h[i], h[j] = h[j], h[i] }
func (h *minHeap) Push(x interface{}) { *h = append(*h, x.(candidate)) }
func (h *minHeap) Pop() interface{} {
	old := *h
	n := len(old)
	x := old[n-1]
	*h = old[:n-1]
	return x
}

// maxHeap por distância (maior primeiro). Usado pra manter top-ef.
type maxHeap []candidate

func (h maxHeap) Len() int            { return len(h) }
func (h maxHeap) Less(i, j int) bool  { return h[i].dist > h[j].dist }
func (h maxHeap) Swap(i, j int)       { h[i], h[j] = h[j], h[i] }
func (h *maxHeap) Push(x interface{}) { *h = append(*h, x.(candidate)) }
func (h *maxHeap) Pop() interface{} {
	old := *h
	n := len(old)
	x := old[n-1]
	*h = old[:n-1]
	return x
}

// greedyLayer faz busca gulosa em uma camada: parte de `from`, segue pro
// vizinho mais próximo de q até nenhum melhorar. Retorna (final, dist final).
func (b *Builder) greedyLayer(from uint32, fromD float32, q *[Dim]float32, layer int8) (uint32, float32) {
	curr := from
	currD := fromD
	for {
		nbrs := b.neighborsBuild(curr, layer)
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

// beamSearchLayer faz busca por feixe (ef candidatos simultâneos) na camada.
// Retorna lista de [(dist, node)] do tamanho até ef, ordenada por dist asc.
//
// Algoritmo 2 do paper.
func (b *Builder) beamSearchLayer(q *[Dim]float32, entries []candidate, ef int, layer int8) []candidate {
	visited := make(map[uint32]struct{}, ef*2)
	var cands minHeap // candidatos por explorar (menor dist primeiro)
	var top maxHeap   // top-ef (maior dist no topo, fácil de remover)

	for _, e := range entries {
		visited[e.node] = struct{}{}
		heap.Push(&cands, e)
		heap.Push(&top, e)
	}
	// Mantém |top| <= ef.
	for top.Len() > ef {
		heap.Pop(&top)
	}

	for cands.Len() > 0 {
		c := heap.Pop(&cands).(candidate)
		worst := top[0].dist // pior do top atual
		if c.dist > worst && top.Len() >= ef {
			break // não há como melhorar
		}
		for _, v := range b.neighborsBuild(c.node, layer) {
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

	// Drena top → slice ordenada asc.
	out := make([]candidate, top.Len())
	for i := len(out) - 1; i >= 0; i-- {
		out[i] = heap.Pop(&top).(candidate)
	}
	return out
}

// Build materializa o grafo. Insere todos os N nós sequencialmente.
//
// Reporta progresso a cada 50k inserções pra acompanhamento offline.
func Build(base *knn.Index, M, Mmax0, efConstruction int, seed int64) *Builder {
	b := NewBuilder(base, M, Mmax0, efConstruction, seed)
	N := base.N
	for i := 0; i < N; i++ {
		b.Insert(uint32(i))
		if (i+1)%50_000 == 0 {
			log.Printf("hnsw build: %d/%d (%.1f%%)", i+1, N, 100*float64(i+1)/float64(N))
		}
	}
	log.Printf("hnsw build: %d/%d (100.0%%)  topLevel=%d", N, N, b.topLevel)
	return b
}
