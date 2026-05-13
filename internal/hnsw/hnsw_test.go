// Teste de correção da implementação HNSW.
//
// Gera dataset sintético (clusters em 14D), constrói índice, faz queries,
// compara com ground truth brute force. Exige recall@5 >= 0.85 em média.
//
// Também testa save/load: constrói, persiste em diretório temp, recarrega
// e verifica que as buscas retornam os mesmos resultados.

package hnsw

import (
	"math/rand"
	"os"
	"path/filepath"
	"testing"

	"github.com/anjogal/rinha-2026-go/internal/knn"
)

// makeSyntheticBase gera um *knn.Index sintético em memória (sem mmap).
// 5 clusters em 14D, n pontos por cluster.
func makeSyntheticBase(t *testing.T, perCluster int, seed int64) *knn.Index {
	t.Helper()
	rng := rand.New(rand.NewSource(seed))
	numClusters := 5
	N := numClusters * perCluster

	vecs := make([]float32, N*Dim)
	labels := make([]byte, N)

	// Centros em [0,1]^14, ruído gaussiano pequeno em torno.
	centers := make([][Dim]float32, numClusters)
	for c := 0; c < numClusters; c++ {
		for d := 0; d < Dim; d++ {
			centers[c][d] = float32(rng.Float64())
		}
	}

	for c := 0; c < numClusters; c++ {
		for i := 0; i < perCluster; i++ {
			idx := c*perCluster + i
			for d := 0; d < Dim; d++ {
				vecs[idx*Dim+d] = centers[c][d] + float32(rng.NormFloat64()*0.05)
			}
			if rng.Float64() < 0.1 {
				labels[idx] = 1 // 10% fraudes
			}
		}
	}

	return &knn.Index{N: N, Vectors: vecs, Labels: labels}
}

// bruteTopK retorna os k vizinhos mais próximos por força bruta.
func bruteTopK(base *knn.Index, q [Dim]float32, k int) []uint32 {
	type pair struct {
		idx  uint32
		dist float32
	}
	pairs := make([]pair, base.N)
	for i := 0; i < base.N; i++ {
		var s float32
		for d := 0; d < Dim; d++ {
			delta := base.Vectors[i*Dim+d] - q[d]
			s += delta * delta
		}
		pairs[i] = pair{idx: uint32(i), dist: s}
	}
	// Seleção parcial: K pequenos por troca repetida.
	for i := 0; i < k; i++ {
		minIdx := i
		for j := i + 1; j < len(pairs); j++ {
			if pairs[j].dist < pairs[minIdx].dist {
				minIdx = j
			}
		}
		pairs[i], pairs[minIdx] = pairs[minIdx], pairs[i]
	}
	out := make([]uint32, k)
	for i := 0; i < k; i++ {
		out[i] = pairs[i].idx
	}
	return out
}

func TestHNSW_BuildAndSearch_Recall(t *testing.T) {
	base := makeSyntheticBase(t, 200, 1) // 1000 pontos
	builder := Build(base, 8, 16, 50, 7)

	// Materializa em CSR runtime in-memory (sem persistir).
	h := materializeForTest(builder)

	// 100 queries: pontos do base perturbados ligeiramente.
	rng := rand.New(rand.NewSource(99))
	K := 5
	hits := 0
	total := 0
	for q := 0; q < 100; q++ {
		idx := rng.Intn(base.N)
		var qv [Dim]float32
		for d := 0; d < Dim; d++ {
			qv[d] = base.Vectors[idx*Dim+d] + float32(rng.NormFloat64()*0.005)
		}
		got := h.searchTopK(&qv, K, 50)
		gotSet := make(map[uint32]struct{}, K)
		for _, r := range got {
			gotSet[r.node] = struct{}{}
		}
		truth := bruteTopK(base, qv, K)
		for _, ti := range truth {
			if _, ok := gotSet[ti]; ok {
				hits++
			}
		}
		total += K
	}
	recall := float64(hits) / float64(total)
	t.Logf("recall@5 = %.3f (hits=%d/%d)", recall, hits, total)
	if recall < 0.85 {
		t.Fatalf("recall@5 muito baixo: %.3f (esperado >= 0.85)", recall)
	}
}

func TestHNSW_SaveLoad_RoundTrip(t *testing.T) {
	base := makeSyntheticBase(t, 100, 2) // 500 pontos
	builder := Build(base, 6, 12, 40, 11)

	dir := filepath.Join(t.TempDir(), "hnsw")
	if err := builder.Save(dir); err != nil {
		t.Fatalf("Save: %v", err)
	}
	// Confirma que arquivos foram criados.
	entries, _ := os.ReadDir(dir)
	if len(entries) < 3 {
		t.Fatalf("esperado >=3 arquivos, encontrado %d", len(entries))
	}

	loaded, err := Load(dir, base)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer loaded.Close()

	// Confirma metadata.
	if loaded.M != 6 || loaded.Mmax0 != 12 {
		t.Errorf("metadata mismatch: M=%d Mmax0=%d", loaded.M, loaded.Mmax0)
	}
	if loaded.TopLevel != builder.topLevel {
		t.Errorf("topLevel mismatch: got %d, expected %d", loaded.TopLevel, builder.topLevel)
	}

	// Sanity: faz uma busca e checa que algo retorna.
	var q [Dim]float32
	for d := 0; d < Dim; d++ {
		q[d] = base.Vectors[d]
	}
	results := loaded.searchTopK(&q, 5, 30)
	if len(results) == 0 {
		t.Fatal("searchTopK retornou vazio")
	}
	// O nó 0 deve estar entre os 5 (é o próprio query).
	found := false
	for _, r := range results {
		if r.node == 0 {
			found = true
			break
		}
	}
	if !found {
		t.Errorf("nó 0 não está entre top-5 do próprio query")
	}
}

// TestHNSW_BuildParallel_Recall — mesma rotina do test serial, mas via BuildParallel.
// Roda com -race para flagrar data races em locks de inserção concorrente.
func TestHNSW_BuildParallel_Recall(t *testing.T) {
	base := makeSyntheticBase(t, 200, 1)
	builder := BuildParallel(base, 8, 16, 50, 7, 4) // 4 workers

	h := materializeForTest(builder)

	rng := rand.New(rand.NewSource(99))
	K := 5
	hits := 0
	total := 0
	for q := 0; q < 100; q++ {
		idx := rng.Intn(base.N)
		var qv [Dim]float32
		for d := 0; d < Dim; d++ {
			qv[d] = base.Vectors[idx*Dim+d] + float32(rng.NormFloat64()*0.005)
		}
		got := h.searchTopK(&qv, K, 50)
		gotSet := make(map[uint32]struct{}, K)
		for _, r := range got {
			gotSet[r.node] = struct{}{}
		}
		truth := bruteTopK(base, qv, K)
		for _, ti := range truth {
			if _, ok := gotSet[ti]; ok {
				hits++
			}
		}
		total += K
	}
	recall := float64(hits) / float64(total)
	t.Logf("parallel recall@5 = %.3f (hits=%d/%d)", recall, hits, total)
	if recall < 0.80 {
		t.Fatalf("recall@5 muito baixo em build paralelo: %.3f (esperado >= 0.80)", recall)
	}
}

// materializeForTest cria um *HNSW in-memory a partir do builder sem
// passar por arquivos. Útil pra testes não tocarem disco.
func materializeForTest(b *Builder) *HNSW {
	N := b.base.N
	numLayers := int(b.topLevel) + 1
	h := &HNSW{
		M:              b.M,
		Mmax0:          b.Mmax0,
		EfConstruction: b.EfConstruction,
		Base:           b.base,
		Levels:         append([]int8(nil), b.levels...),
		Entry:          b.entry,
		TopLevel:       b.topLevel,
		Layers:         make([]layerCSR, numLayers),
	}

	for layer := 0; layer < numLayers; layer++ {
		var nodes []uint32
		var nbrsOf func(uint32) []uint32

		if layer == 0 {
			nbrsOf = func(n uint32) []uint32 { return b.layer0[n] }
		} else {
			m := b.upper[layer-1]
			nodes = make([]uint32, 0, len(m))
			for k := range m {
				nodes = append(nodes, k)
			}
			sortUint32(nodes)
			mref := m
			nbrsOf = func(n uint32) []uint32 { return mref[n] }
		}

		count := len(nodes)
		if layer == 0 {
			count = N
		}
		offsets := make([]int32, count+1)
		var total int64
		for i := 0; i < count; i++ {
			var id uint32
			if layer == 0 {
				id = uint32(i)
			} else {
				id = nodes[i]
			}
			total += int64(len(nbrsOf(id)))
			offsets[i+1] = int32(total)
		}
		edges := make([]uint32, total)
		for i := 0; i < count; i++ {
			var id uint32
			if layer == 0 {
				id = uint32(i)
			} else {
				id = nodes[i]
			}
			copy(edges[offsets[i]:offsets[i+1]], nbrsOf(id))
		}

		lc := layerCSR{Nodes: nodes, Offsets: offsets, Edges: edges}
		lc.buildIdxOf()
		h.Layers[layer] = lc
	}
	return h
}
