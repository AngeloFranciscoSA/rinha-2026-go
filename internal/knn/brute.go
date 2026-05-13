// KNN brute force tight loop.
//
// Para cada query, calcula distância (ao quadrado) a todos os N vetores,
// mantém um top-K pequeno em memória.
//
// Diferente do Python que usa argpartition O(N), aqui usamos uma estratégia
// O(N*K) por insertion num heap pequeno. Para K=5 isso é mais rápido na
// prática que ordenar parcialmente N=3M elementos, porque K é tiny e
// constante.

package knn

const (
	K              = 5
	FraudThreshold = 0.6
)

// Score retorna fraud_score (0..1) para o vetor de query q.
//
// q é um array fixo [14]float32 — passado por valor, fica na stack do
// caller. Sem alocação no heap.
//
// `dist^2` é mantido sem sqrt — sqrt é monotônica, não muda a ordenação.
func (ix *Index) Score(q [Dim]float32) float32 {
	// topDist mantém os K menores quadrados de distância vistos até agora.
	// topIdx mantém os índices correspondentes.
	// Estrutura: array simples (K=5 é minúsculo, busca linear é mais
	// rápida que qualquer heap formal).
	var topDist [K]float32
	var topIdx [K]int
	for i := range topDist {
		topDist[i] = 1<<31 - 1 // efetivamente +inf para float32 grande
	}

	vectors := ix.Vectors
	N := ix.N

	for i := 0; i < N; i++ {
		off := i * Dim
		// Distância ao quadrado entre q e vectors[i].
		// Loop unrolled à mão. Em 14 dim o compilador gera bom código
		// mesmo sem unroll, mas explicitar deixa intenção clara e ajuda
		// algumas versões antigas do compilador.
		d0 := vectors[off+0] - q[0]
		d1 := vectors[off+1] - q[1]
		d2 := vectors[off+2] - q[2]
		d3 := vectors[off+3] - q[3]
		d4 := vectors[off+4] - q[4]
		d5 := vectors[off+5] - q[5]
		d6 := vectors[off+6] - q[6]
		d7 := vectors[off+7] - q[7]
		d8 := vectors[off+8] - q[8]
		d9 := vectors[off+9] - q[9]
		d10 := vectors[off+10] - q[10]
		d11 := vectors[off+11] - q[11]
		d12 := vectors[off+12] - q[12]
		d13 := vectors[off+13] - q[13]
		dist := d0*d0 + d1*d1 + d2*d2 + d3*d3 + d4*d4 + d5*d5 +
			d6*d6 + d7*d7 + d8*d8 + d9*d9 + d10*d10 + d11*d11 +
			d12*d12 + d13*d13

		// Early skip: se dist >= maior atual no top, ignora.
		// Achar o "maior atual" é busca linear em 5 itens — barato.
		maxIdx := 0
		maxVal := topDist[0]
		for j := 1; j < K; j++ {
			if topDist[j] > maxVal {
				maxVal = topDist[j]
				maxIdx = j
			}
		}

		if dist < maxVal {
			topDist[maxIdx] = dist
			topIdx[maxIdx] = i
		}
	}

	// Conta fraudes entre os K.
	frauds := 0
	for j := 0; j < K; j++ {
		if ix.Labels[topIdx[j]] == 1 {
			frauds++
		}
	}
	return float32(frauds) / float32(K)
}

// Decide retorna (approved, fraud_score).
func (ix *Index) Decide(q [Dim]float32) (bool, float32) {
	s := ix.Score(q)
	return s < FraudThreshold, s
}
