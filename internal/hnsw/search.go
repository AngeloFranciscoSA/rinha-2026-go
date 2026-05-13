// Busca top-K em runtime. Lê CSR achatado (read-only, idealmente mmap).
//
// Algoritmo K-NN do paper (Algorithm 5):
//   1. Greedy descent do entry point até a camada 1 (1 vizinho por passo).
//   2. Beam search com ef na camada 0 (mantém top-K).
//
// Sem alocação no hot path: visited é map reutilizado por chamada (alocado
// uma vez por request), heaps são slices reusadas se passadas externamente.
//
// Para K=5 simples, mantemos um array fixo top-K (heap formal seria
// overkill).

package hnsw

import "container/heap"

// K e FraudThreshold espelham os de knn (mantidos sincronizados; deveriam
// idealmente reusar knn.K direto, mas knn.K não é exportado como const
// utilizável aqui sem ciclo de tipos).
const (
	K              = 5
	FraudThreshold = float32(0.6)
)

// Decide retorna (approved, fraud_score) executando busca KNN.
//
// efSearch controla tamanho do beam na camada 0. 50 é default razoável
// (recall ~99% em 14D, p99 < 1ms estimado).
func (h *HNSW) Decide(q [Dim]float32, efSearch int) (bool, float32) {
	s := h.Score(q, efSearch)
	return s < FraudThreshold, s
}

// Score retorna fraud_score (fração de fraudes entre os K vizinhos).
func (h *HNSW) Score(q [Dim]float32, efSearch int) float32 {
	if efSearch < K {
		efSearch = K
	}
	results := h.searchTopK(&q, K, efSearch)
	frauds := 0
	for _, r := range results {
		if h.Base.Labels[r.node] == 1 {
			frauds++
		}
	}
	return float32(frauds) / float32(K)
}

// searchTopK retorna os k nós mais próximos (dist asc).
func (h *HNSW) searchTopK(q *[Dim]float32, k, ef int) []candidate {
	if len(h.Layers) == 0 {
		return nil
	}

	// 1) Greedy descent: top_level → 1.
	curr := h.Entry
	currD := h.dist2Idx(curr, q)
	for l := h.TopLevel; l > 0; l-- {
		for {
			nbrs := h.Layers[l].neighbors(curr)
			bestNode := curr
			bestD := currD
			for _, v := range nbrs {
				d := h.dist2Idx(v, q)
				if d < bestD {
					bestD = d
					bestNode = v
				}
			}
			if bestNode == curr {
				break
			}
			curr = bestNode
			currD = bestD
		}
	}

	// 2) Beam search na camada 0.
	visited := make(map[uint32]struct{}, ef*4)
	visited[curr] = struct{}{}
	var cands minHeap
	var top maxHeap
	heap.Push(&cands, candidate{node: curr, dist: currD})
	heap.Push(&top, candidate{node: curr, dist: currD})

	for cands.Len() > 0 {
		c := heap.Pop(&cands).(candidate)
		if c.dist > top[0].dist && top.Len() >= ef {
			break
		}
		for _, v := range h.Layers[0].neighbors(c.node) {
			if _, seen := visited[v]; seen {
				continue
			}
			visited[v] = struct{}{}
			d := h.dist2Idx(v, q)
			if top.Len() < ef || d < top[0].dist {
				heap.Push(&cands, candidate{node: v, dist: d})
				heap.Push(&top, candidate{node: v, dist: d})
				if top.Len() > ef {
					heap.Pop(&top)
				}
			}
		}
	}

	// Drena top → ordena asc → corta em k.
	results := make([]candidate, top.Len())
	for i := len(results) - 1; i >= 0; i-- {
		results[i] = heap.Pop(&top).(candidate)
	}
	if len(results) > k {
		results = results[:k]
	}
	return results
}
