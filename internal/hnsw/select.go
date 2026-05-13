// Heurística de seleção de vizinhos (Algorithm 4 do paper).
//
// Versão ingênua "M mais próximos" cria clusters densamente conectados,
// sem pontes diretas pra outros clusters. Busca fica presa em mínimo local.
//
// Heurística do paper: nunca conecta a um candidato c se já existe um
// vizinho r escolhido tal que dist(c, r) < dist(c, q). Em palavras:
// "se já tenho alguém mais perto de c do que eu, c não precisa apontar
// pra mim — ele já alcança esse cluster via o outro vizinho."
//
// Resultado: arestas espalhadas em DIREÇÕES diferentes ao redor de q.
// O grafo vira "navegável" — você pode atravessar o espaço todo.

package hnsw

import "sort"

// selectNeighborsHeuristic escolhe até `m` vizinhos para o nó `q` a partir
// de `candidates` (já ordenados por distância asc).
//
// extendCandidates: se true, expande pelos vizinhos dos vizinhos dos candidatos
// antes de filtrar — útil em camadas baixas com `M_max0`. Mantemos simples
// (default false). Pra dataset 14D, false é suficiente.
//
// keepPrunedConnections: o paper sugere preencher até m com candidatos
// descartados ("never disconnect"). Implementamos por padrão (`true`).
func (b *Builder) selectNeighborsHeuristic(q uint32, candidates []candidate, m int, keepPrunedConnections bool) []uint32 {
	if len(candidates) == 0 {
		return nil
	}

	// Garante ordem ascendente por distância pro algoritmo.
	if !sort.SliceIsSorted(candidates, func(i, j int) bool {
		return candidates[i].dist < candidates[j].dist
	}) {
		sort.Slice(candidates, func(i, j int) bool {
			return candidates[i].dist < candidates[j].dist
		})
	}

	picks := make([]uint32, 0, m)
	pruned := make([]candidate, 0, len(candidates))

	for _, c := range candidates {
		if c.node == q {
			continue // não conecta consigo mesmo
		}
		if len(picks) >= m {
			break
		}
		keep := true
		for _, r := range picks {
			// Se já tenho vizinho r MAIS PERTO de c do que q está de c, descarta c.
			if b.distNN(c.node, r) < c.dist {
				keep = false
				break
			}
		}
		if keep {
			picks = append(picks, c.node)
		} else {
			pruned = append(pruned, c)
		}
	}

	// keepPrunedConnections: preenche slots sobrando com candidatos descartados
	// (em ordem original = ordem de distância). Mantém grau cheio.
	if keepPrunedConnections {
		for _, c := range pruned {
			if len(picks) >= m {
				break
			}
			picks = append(picks, c.node)
		}
	}
	return picks
}
