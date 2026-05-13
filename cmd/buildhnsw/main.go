// cmd/buildhnsw — constrói índice HNSW offline e persiste em disco.
//
// Uso:
//
//	./buildhnsw [-data data] [-out data/hnsw] [-m 16] [-mmax0 32] [-ef 100]
//
// Lê data/vectors.bin + data/labels.bin (gerados por cmd/preprocess), constrói
// o grafo HNSW em memória, achatado em CSR e escrito em -out.
//
// Custo memória durante build: ~1-2GB pra 3M vetores 14D. Após persist, runtime
// só faz mmap e RSS volta ao baseline (~10MB).
package main

import (
	"flag"
	"log"
	"os"
	"runtime"
	"time"

	"github.com/anjogal/rinha-2026-go/internal/hnsw"
	"github.com/anjogal/rinha-2026-go/internal/knn"
)

func main() {
	dataDir := flag.String("data", "data", "diretório com vectors.bin/labels.bin")
	outDir := flag.String("out", "data/hnsw", "diretório de saída para o índice")
	m := flag.Int("m", hnsw.DefaultM, "M (grau máximo em L>0)")
	mmax0 := flag.Int("mmax0", hnsw.DefaultMmax0, "M_max0 (grau máximo em L0)")
	ef := flag.Int("ef", hnsw.DefaultEfConstruction, "ef_construction (tamanho do beam durante build)")
	seed := flag.Int64("seed", 42, "random seed (níveis)")
	workers := flag.Int("workers", 0, "goroutines paralelas (0=NumCPU; 1=serial)")
	flag.Parse()

	log.Printf("hnsw build offline")
	log.Printf("  data:           %s", *dataDir)
	log.Printf("  out:            %s", *outDir)
	log.Printf("  M:              %d", *m)
	log.Printf("  Mmax0:          %d", *mmax0)
	log.Printf("  efConstruction: %d", *ef)
	log.Printf("  workers:        %d", *workers)

	t0 := time.Now()
	base, err := knn.Load(*dataDir)
	if err != nil {
		log.Fatalf("knn.Load: %v", err)
	}
	defer base.Close()
	log.Printf("base carregado: %d vetores em %s", base.N, time.Since(t0).Round(time.Millisecond))

	tBuild := time.Now()
	var builder *hnsw.Builder
	if *workers == 1 {
		builder = hnsw.Build(base, *m, *mmax0, *ef, *seed)
	} else {
		builder = hnsw.BuildParallel(base, *m, *mmax0, *ef, *seed, *workers)
	}
	dt := time.Since(tBuild)

	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	log.Printf("build concluído em %s — heap allocs vivos: %.1f MB",
		dt.Round(time.Second), float64(ms.HeapAlloc)/1024/1024)

	tSave := time.Now()
	if err := builder.Save(*outDir); err != nil {
		log.Fatalf("Save: %v", err)
	}
	log.Printf("persistido em %s em %s", *outDir, time.Since(tSave).Round(time.Millisecond))

	// Tamanhos dos arquivos pra orientar memory budget
	total := dirSize(*outDir)
	log.Printf("tamanho total em disco: %.1f MB", float64(total)/1024/1024)

	log.Printf("✓ tudo OK em %s total", time.Since(t0).Round(time.Second))
}

func dirSize(dir string) int64 {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return 0
	}
	var total int64
	for _, e := range entries {
		if !e.Type().IsRegular() {
			continue
		}
		info, err := e.Info()
		if err != nil {
			continue
		}
		total += info.Size()
	}
	return total
}
