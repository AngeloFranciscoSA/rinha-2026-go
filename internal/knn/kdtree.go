// KD-Tree custom em Go.
//
// Diferente do sklearn em Python (CPython chamando C++ compilado), aqui
// implementamos a estrutura inteira em Go puro. Educacional + zero deps.
//
// Layout: array de nós + índices em arrays planos (cache-friendly).
//
// ALGORITMO
// ---------
// Construção:
//   1. Escolhe a dimensão com maior variância.
//   2. Ordena os índices pela coordenada nessa dimensão.
//   3. Pega a mediana → ponto de split.
//   4. Divide em duas metades, recursão.
//   5. Para quando o número de pontos ≤ leafSize.
//
// Busca top-K:
//   1. Desce até a folha que contém o query (na coordenada do split).
//   2. Calcula distância aos pontos da folha → top-K iniciais.
//   3. Sobe a árvore. Em cada nó pai, se a hipersfera de raio = maior
//      distância no top-K cruza o hiperplano, desce no outro filho.
//   4. Para quando a raiz foi visitada.

package knn

import (
	"sort"
)

const leafSize = 40

type kdNode struct {
	// Folha: pontos[lo:hi] são os índices originais no array de vetores.
	// Nó interno: split, axis válidos; lo/hi delimitam o range total
	// abrangido (útil pra debug, não usado no algoritmo).
	axis     uint8   // dimensão de split (0..13)
	leaf     bool    // true se é folha
	split    float32 // valor de split na dimensão `axis`
	leftIdx  int32   // índice do filho esquerdo no slice nodes (-1 se folha)
	rightIdx int32   // índice do filho direito
	lo, hi   int32   // range em ix.order[] (só pra folhas)
}

// KDTreeIndex envolve a árvore + referências aos dados originais.
type KDTreeIndex struct {
	base  *Index   // vetores + labels (mmap)
	nodes []kdNode // estrutura da árvore
	order []int32  // permutação dos índices: order[i] = índice no Index original
	root  int32
}

// BuildKDTree constrói a árvore a partir do Index já carregado.
// Custo: O(N log N). Pra 3M vetores → ~5-10s.
func BuildKDTree(base *Index) *KDTreeIndex {
	n := base.N
	order := make([]int32, n)
	for i := range order {
		order[i] = int32(i)
	}

	t := &KDTreeIndex{
		base:  base,
		order: order,
		nodes: make([]kdNode, 0, 2*n/leafSize),
	}
	t.root = t.build(0, int32(n))
	return t
}

// build constrói recursivamente. Retorna o índice do nó criado.
func (t *KDTreeIndex) build(lo, hi int32) int32 {
	idx := int32(len(t.nodes))
	t.nodes = append(t.nodes, kdNode{})

	count := hi - lo
	if count <= leafSize {
		t.nodes[idx] = kdNode{
			leaf:     true,
			leftIdx:  -1,
			rightIdx: -1,
			lo:       lo,
			hi:       hi,
		}
		return idx
	}

	// Escolhe o eixo de maior variância para reduzir profundidade da árvore.
	// Variância = E[X²] - (E[X])². Em uma passada calcula soma e soma de quadrados.
	bestAxis := uint8(0)
	bestVar := float32(-1)
	for ax := uint8(0); ax < Dim; ax++ {
		var sum, sumSq float64
		for i := lo; i < hi; i++ {
			v := float64(t.base.Vectors[int(t.order[i])*Dim+int(ax)])
			sum += v
			sumSq += v * v
		}
		mean := sum / float64(count)
		variance := float32(sumSq/float64(count) - mean*mean)
		if variance > bestVar {
			bestVar = variance
			bestAxis = ax
		}
	}

	// Ordena order[lo:hi] pelo valor da dimensão bestAxis.
	// sort.Slice usa quicksort. Alternativa: nth_element pra O(N), mas
	// sort.Slice em ~100k itens é rápido o bastante.
	axisCopy := bestAxis // captura para closure
	sub := t.order[lo:hi]
	sort.Slice(sub, func(a, b int) bool {
		va := t.base.Vectors[int(sub[a])*Dim+int(axisCopy)]
		vb := t.base.Vectors[int(sub[b])*Dim+int(axisCopy)]
		return va < vb
	})

	mid := lo + count/2
	splitVal := t.base.Vectors[int(t.order[mid])*Dim+int(bestAxis)]

	leftChild := t.build(lo, mid)
	rightChild := t.build(mid, hi)

	// IMPORTANTE: o append acima pode ter realocado t.nodes. Pegamos a
	// referência por idx (não por ponteiro) e reescrevemos por idx.
	t.nodes[idx] = kdNode{
		axis:     bestAxis,
		leaf:     false,
		split:    splitVal,
		leftIdx:  leftChild,
		rightIdx: rightChild,
		lo:       lo,
		hi:       hi,
	}
	return idx
}

// kdTopK guarda os K menores quadrados de distância vistos.
// Array fixo K=5, sem heap dinâmico (cache-friendly e simples).
type kdTopK struct {
	dist [K]float32
	idx  [K]int32
}

func newTopK() kdTopK {
	var t kdTopK
	for i := range t.dist {
		t.dist[i] = 1e30
	}
	return t
}

// maxDist retorna o maior valor atual no top-K.
func (t *kdTopK) maxDist() float32 {
	max := t.dist[0]
	for i := 1; i < K; i++ {
		if t.dist[i] > max {
			max = t.dist[i]
		}
	}
	return max
}

// add tenta inserir (d, ix). Se d < maior atual, substitui.
func (t *kdTopK) add(d float32, ix int32) {
	maxIdx := 0
	maxVal := t.dist[0]
	for i := 1; i < K; i++ {
		if t.dist[i] > maxVal {
			maxVal = t.dist[i]
			maxIdx = i
		}
	}
	if d < maxVal {
		t.dist[maxIdx] = d
		t.idx[maxIdx] = ix
	}
}

// Score retorna fraud_score usando a árvore.
func (t *KDTreeIndex) Score(q [Dim]float32) float32 {
	top := newTopK()
	t.query(t.root, q, &top)

	frauds := 0
	for i := 0; i < K; i++ {
		if t.base.Labels[top.idx[i]] == 1 {
			frauds++
		}
	}
	return float32(frauds) / float32(K)
}

// Decide retorna (approved, fraud_score).
func (t *KDTreeIndex) Decide(q [Dim]float32) (bool, float32) {
	s := t.Score(q)
	return s < FraudThreshold, s
}

// query é recursivo. Em 14D a profundidade média é ~log2(3M/40) ≈ 16.
// Stack overhead minúsculo.
func (t *KDTreeIndex) query(nodeIdx int32, q [Dim]float32, top *kdTopK) {
	node := &t.nodes[nodeIdx]

	if node.leaf {
		// Brute force sobre os pontos da folha.
		for i := node.lo; i < node.hi; i++ {
			orig := int(t.order[i])
			off := orig * Dim
			d0 := t.base.Vectors[off+0] - q[0]
			d1 := t.base.Vectors[off+1] - q[1]
			d2 := t.base.Vectors[off+2] - q[2]
			d3 := t.base.Vectors[off+3] - q[3]
			d4 := t.base.Vectors[off+4] - q[4]
			d5 := t.base.Vectors[off+5] - q[5]
			d6 := t.base.Vectors[off+6] - q[6]
			d7 := t.base.Vectors[off+7] - q[7]
			d8 := t.base.Vectors[off+8] - q[8]
			d9 := t.base.Vectors[off+9] - q[9]
			d10 := t.base.Vectors[off+10] - q[10]
			d11 := t.base.Vectors[off+11] - q[11]
			d12 := t.base.Vectors[off+12] - q[12]
			d13 := t.base.Vectors[off+13] - q[13]
			dist := d0*d0 + d1*d1 + d2*d2 + d3*d3 + d4*d4 + d5*d5 +
				d6*d6 + d7*d7 + d8*d8 + d9*d9 + d10*d10 + d11*d11 +
				d12*d12 + d13*d13
			top.add(dist, int32(orig))
		}
		return
	}

	// Decide qual filho visitar primeiro: o do mesmo "lado" do query.
	diff := q[node.axis] - node.split
	var near, far int32
	if diff < 0 {
		near, far = node.leftIdx, node.rightIdx
	} else {
		near, far = node.rightIdx, node.leftIdx
	}

	// Sempre desce no mais próximo.
	t.query(near, q, top)

	// Só visita o lado distante se a hipersfera dos K atuais CRUZA
	// o hiperplano. Critério: |diff|² < maior distância atual.
	if diff*diff < top.maxDist() {
		t.query(far, q, top)
	}
}
