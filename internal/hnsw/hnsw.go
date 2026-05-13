// Package hnsw — implementação from scratch de Hierarchical Navigable Small
// World (Malkov & Yashunin, 2016).
//
// Layout em duas vidas:
//
//  1. BUILD (offline, RAM pesada permitida):
//     - per-node edge slices.
//     - layer 0 denso (3M slices).
//     - layers >0 esparsos via map (camadas pequenas).
//     - construção serial (paralelização adiada).
//
//  2. RUNTIME (container 350MB):
//     - tudo em CSR achatado, mmap'd dos arquivos.
//     - apenas page cache; RSS quase zero.
//     - busca top-K sem alocar heap.
//
// Layout CSR:
//
//	levels[N]              int8     nível de cada nó
//	per layer:
//	  nodes[layerN]        uint32   ID dos nós que estão nessa camada (L>0 só)
//	  offsets[len+1]       int32    prefix sums: edges[offsets[i]:offsets[i+1]]
//	  edges[edges_count]   uint32   IDs dos vizinhos achatados
//
// L0 omite o array `nodes` porque inclui todos os índices [0..N).
package hnsw

import (
	"math"
	"math/rand"

	"github.com/anjogal/rinha-2026-go/internal/knn"
)

// Dim alias pra clareza.
const Dim = knn.Dim

// Defaults seguindo paper.
const (
	DefaultM              = 16
	DefaultMmax0          = 32
	DefaultEfConstruction = 100
	DefaultEfSearch       = 50
)

// HNSW é a estrutura principal — runtime + build compartilham.
// Em runtime, os campos `*Slice` apontam pra memória mmap'd.
// Em build, são slices Go alocadas.
type HNSW struct {
	M              int
	Mmax0          int
	EfConstruction int
	mL             float64

	Base *knn.Index // mmap dos vetores

	// Nível de cada nó.
	Levels []int8

	// CSR por camada. layerCSR[0] é a camada base.
	Layers []layerCSR

	Entry    uint32 // ponto de entrada
	TopLevel int8
}

// layerCSR é o formato achatado de uma camada.
//
// Para L=0, Nodes é nil (camada inclui todos os nós: id = índice no Offsets).
// Para L>0, Nodes contém os IDs dos nós que pertencem à camada. Os arrays
// Offsets e Edges são indexados pela posição em Nodes (não pelo ID global).
type layerCSR struct {
	Nodes   []uint32 // IDs originais (nil em L0)
	Offsets []int32  // len = len(nodes_in_layer) + 1
	Edges   []uint32 // achatado: edges[offsets[i]:offsets[i+1]] = vizinhos do i-ésimo nó

	// Tradução ID global → posição em Nodes (cache local). Construído lazy.
	idxOf map[uint32]int32
}

// neighbors retorna a slice de vizinhos de um node em uma camada.
// Para L0 a tradução é direta (node ID = índice).
// Para L>0 usa idxOf.
func (lc *layerCSR) neighbors(node uint32) []uint32 {
	var pos int32
	if lc.Nodes == nil {
		pos = int32(node)
	} else {
		p, ok := lc.idxOf[node]
		if !ok {
			return nil
		}
		pos = p
	}
	return lc.Edges[lc.Offsets[pos]:lc.Offsets[pos+1]]
}

// buildIdxOf preenche o cache idxOf depois de Nodes estar fixo.
func (lc *layerCSR) buildIdxOf() {
	if lc.Nodes == nil {
		return
	}
	lc.idxOf = make(map[uint32]int32, len(lc.Nodes))
	for i, id := range lc.Nodes {
		lc.idxOf[id] = int32(i)
	}
}

// ============================================================================
// distância
// ============================================================================

// dist2Idx retorna a distância ao quadrado entre o vetor com índice a e o
// query q. Loop manual para 14 dim — compilador gera SSE/AVX em x86_64.
func (h *HNSW) dist2Idx(a uint32, q *[Dim]float32) float32 {
	off := int(a) * Dim
	v := h.Base.Vectors
	d0 := v[off+0] - q[0]
	d1 := v[off+1] - q[1]
	d2 := v[off+2] - q[2]
	d3 := v[off+3] - q[3]
	d4 := v[off+4] - q[4]
	d5 := v[off+5] - q[5]
	d6 := v[off+6] - q[6]
	d7 := v[off+7] - q[7]
	d8 := v[off+8] - q[8]
	d9 := v[off+9] - q[9]
	d10 := v[off+10] - q[10]
	d11 := v[off+11] - q[11]
	d12 := v[off+12] - q[12]
	d13 := v[off+13] - q[13]
	return d0*d0 + d1*d1 + d2*d2 + d3*d3 + d4*d4 + d5*d5 +
		d6*d6 + d7*d7 + d8*d8 + d9*d9 + d10*d10 + d11*d11 +
		d12*d12 + d13*d13
}

// dist2IdxIdx entre dois nós (usado em select heuristic).
func (h *HNSW) dist2IdxIdx(a, b uint32) float32 {
	offA := int(a) * Dim
	offB := int(b) * Dim
	v := h.Base.Vectors
	var s float32
	for i := 0; i < Dim; i++ {
		d := v[offA+i] - v[offB+i]
		s += d * d
	}
	return s
}

// ============================================================================
// Builder — em memória, escrita per-node edge slices
// ============================================================================

// Builder mantém estado mutável durante construção. Após build, gera HNSW
// imutável com layerCSR achatados.
type Builder struct {
	M              int
	Mmax0          int
	EfConstruction int
	mL             float64

	base   *knn.Index
	levels []int8

	// L0: dense, indexado por node ID.
	layer0 [][]uint32

	// L>0: esparsos. upper[L-1] é o mapa da camada L.
	upper []map[uint32][]uint32

	entry    uint32
	topLevel int8

	rng *rand.Rand
}

// NewBuilder cria builder com parâmetros default.
func NewBuilder(base *knn.Index, M, Mmax0, efConstruction int, seed int64) *Builder {
	if M == 0 {
		M = DefaultM
	}
	if Mmax0 == 0 {
		Mmax0 = DefaultMmax0
	}
	if efConstruction == 0 {
		efConstruction = DefaultEfConstruction
	}
	return &Builder{
		M:              M,
		Mmax0:          Mmax0,
		EfConstruction: efConstruction,
		mL:             1.0 / math.Log(float64(M)),
		base:           base,
		levels:         make([]int8, 0, base.N),
		layer0:         make([][]uint32, 0, base.N),
		upper:          nil,
		topLevel:       -1,
		rng:            rand.New(rand.NewSource(seed)),
	}
}

// randomLevel sorteia nível pra um novo nó (distribuição exponencial).
func (b *Builder) randomLevel() int8 {
	u := b.rng.Float64()
	if u <= 0 {
		u = 1e-300
	}
	lvl := int(-math.Log(u) * b.mL)
	if lvl > 127 {
		lvl = 127
	}
	return int8(lvl)
}

// vectorOf retorna o vetor do nó como array fixo (stack).
func (b *Builder) vectorOf(node uint32) [Dim]float32 {
	off := int(node) * Dim
	var v [Dim]float32
	copy(v[:], b.base.Vectors[off:off+Dim])
	return v
}

// neighborsBuild retorna a slice de vizinhos durante build, pra qualquer camada.
func (b *Builder) neighborsBuild(node uint32, layer int8) []uint32 {
	if layer == 0 {
		if int(node) < len(b.layer0) {
			return b.layer0[node]
		}
		return nil
	}
	idx := int(layer - 1)
	if idx >= len(b.upper) {
		return nil
	}
	return b.upper[idx][node]
}

// setNeighbors substitui a lista de vizinhos.
func (b *Builder) setNeighbors(node uint32, layer int8, nbrs []uint32) {
	if layer == 0 {
		b.layer0[node] = nbrs
		return
	}
	idx := int(layer - 1)
	for idx >= len(b.upper) {
		b.upper = append(b.upper, make(map[uint32][]uint32))
	}
	b.upper[idx][node] = nbrs
}

// dist between builder's vec and query passed as pointer.
func (b *Builder) dist2(a uint32, q *[Dim]float32) float32 {
	off := int(a) * Dim
	v := b.base.Vectors
	d0 := v[off+0] - q[0]
	d1 := v[off+1] - q[1]
	d2 := v[off+2] - q[2]
	d3 := v[off+3] - q[3]
	d4 := v[off+4] - q[4]
	d5 := v[off+5] - q[5]
	d6 := v[off+6] - q[6]
	d7 := v[off+7] - q[7]
	d8 := v[off+8] - q[8]
	d9 := v[off+9] - q[9]
	d10 := v[off+10] - q[10]
	d11 := v[off+11] - q[11]
	d12 := v[off+12] - q[12]
	d13 := v[off+13] - q[13]
	return d0*d0 + d1*d1 + d2*d2 + d3*d3 + d4*d4 + d5*d5 +
		d6*d6 + d7*d7 + d8*d8 + d9*d9 + d10*d10 + d11*d11 +
		d12*d12 + d13*d13
}

// distNN entre dois nós (usado em heuristic).
func (b *Builder) distNN(a, b2 uint32) float32 {
	v := b.vectorOf(a)
	return b.dist2(b2, &v)
}
