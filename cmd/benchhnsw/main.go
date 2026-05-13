// cmd/benchhnsw — micro-benchmark de latência HNSW em processo.
//
// Carrega índice HNSW persistido via mmap, executa N queries (vetores
// amostrados do próprio dataset + ruído gaussiano pequeno pra simular
// transações novas parecidas com vistas) e reporta p50/p95/p99/máx.
//
// Compara opcionalmente com brute force.
//
// Uso:
//
//	./benchhnsw [-data data] [-hnsw data/hnsw] [-n 5000] [-ef 50] [-cmp]
package main

import (
	"flag"
	"log"
	"math/rand"
	"runtime"
	"sort"
	"time"

	"github.com/anjogal/rinha-2026-go/internal/hnsw"
	"github.com/anjogal/rinha-2026-go/internal/knn"
)

func main() {
	dataDir := flag.String("data", "data", "diretório com vectors.bin/labels.bin")
	hnswDir := flag.String("hnsw", "data/hnsw", "diretório com índice HNSW persistido")
	n := flag.Int("n", 5000, "número de queries pra medir")
	ef := flag.Int("ef", 50, "ef_search")
	cmp := flag.Bool("cmp", false, "também rodar brute force pra comparação")
	noise := flag.Float64("noise", 0.005, "desvio padrão do ruído gaussiano sobre vetor amostrado")
	flag.Parse()

	t0 := time.Now()
	base, err := knn.Load(*dataDir)
	if err != nil {
		log.Fatalf("knn.Load: %v", err)
	}
	defer base.Close()
	log.Printf("base: %d vetores em %s", base.N, time.Since(t0).Round(time.Millisecond))

	t0 = time.Now()
	li, err := hnsw.Load(*hnswDir, base)
	if err != nil {
		log.Fatalf("hnsw.Load: %v", err)
	}
	defer li.Close()
	log.Printf("HNSW mmap'd em %s — M=%d Mmax0=%d topLevel=%d entry=%d",
		time.Since(t0).Round(time.Millisecond), li.M, li.Mmax0, li.TopLevel, li.Entry)

	// Memória atual
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	log.Printf("heap alloc: %.1f MB (mmap não conta aqui)", float64(ms.HeapAlloc)/1024/1024)

	// Gera queries: pontos amostrados do dataset + ruído gaussiano pequeno
	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	queries := make([][hnsw.Dim]float32, *n)
	for i := 0; i < *n; i++ {
		idx := rng.Intn(base.N)
		var q [hnsw.Dim]float32
		for d := 0; d < hnsw.Dim; d++ {
			q[d] = base.Vectors[idx*hnsw.Dim+d] + float32(rng.NormFloat64()*(*noise))
		}
		queries[i] = q
	}
	log.Printf("queries geradas: %d (noise σ=%.4f)", *n, *noise)

	// Warm-up
	log.Printf("warmup 500 queries...")
	for i := 0; i < 500 && i < *n; i++ {
		li.HNSW.Decide(queries[i], *ef)
	}

	// HNSW bench
	hnswLats := make([]time.Duration, *n)
	t0 = time.Now()
	for i, q := range queries {
		tq := time.Now()
		li.HNSW.Decide(q, *ef)
		hnswLats[i] = time.Since(tq)
	}
	hnswTotal := time.Since(t0)

	stats(hnswLats, "HNSW")
	log.Printf("throughput HNSW: %.0f queries/s", float64(*n)/hnswTotal.Seconds())

	if *cmp {
		bruteLats := make([]time.Duration, *n)
		t0 = time.Now()
		for i, q := range queries {
			tq := time.Now()
			base.Decide(q)
			bruteLats[i] = time.Since(tq)
		}
		bruteTotal := time.Since(t0)
		stats(bruteLats, "brute")
		log.Printf("throughput brute: %.0f queries/s", float64(*n)/bruteTotal.Seconds())

		// Confere recall: HNSW retorna mesma decisão que brute na maioria?
		matches := 0
		for _, q := range queries {
			h, _ := li.HNSW.Decide(q, *ef)
			b, _ := base.Decide(q)
			if h == b {
				matches++
			}
		}
		log.Printf("decision agreement HNSW vs brute: %d/%d = %.2f%%",
			matches, *n, 100*float64(matches)/float64(*n))
	}

	runtime.ReadMemStats(&ms)
	log.Printf("heap alloc final: %.1f MB", float64(ms.HeapAlloc)/1024/1024)
}

func stats(lats []time.Duration, label string) {
	sort.Slice(lats, func(i, j int) bool { return lats[i] < lats[j] })
	n := len(lats)
	p50 := lats[n/2]
	p95 := lats[n*95/100]
	p99 := lats[n*99/100]
	max := lats[n-1]
	var sum time.Duration
	for _, l := range lats {
		sum += l
	}
	mean := sum / time.Duration(n)
	log.Printf("%s lats — mean=%s p50=%s p95=%s p99=%s max=%s",
		label, mean.Round(time.Microsecond),
		p50.Round(time.Microsecond), p95.Round(time.Microsecond),
		p99.Round(time.Microsecond), max.Round(time.Microsecond))
}
