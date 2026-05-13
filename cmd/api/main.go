// API HTTP — net/http stdlib, sem framework externo.
//
// Backend selecionável via env KNN_BACKEND:
//   - "brute"  (default): tight loop em 3M vetores. p99 ~20ms.
//   - "kdtree": árvore espacial exata. p99 ~3-5ms.
//   - "hnsw":   ANN HNSW from scratch, lê CSR via mmap. p99 ~1ms.
//
// Para "hnsw", o índice precisa estar pré-construído em $DATA_DIR/hnsw/ via
// cmd/buildhnsw. Configurável via HNSW_DIR (default: $DATA_DIR/hnsw).
package main

import (
	"encoding/json"
	"log"
	"net/http"
	"os"
	"strconv"
	"time"

	"github.com/anjogal/rinha-2026-go/internal/hnsw"
	"github.com/anjogal/rinha-2026-go/internal/knn"
	"github.com/anjogal/rinha-2026-go/internal/vec"
)

const defaultPort = "8080"

// Backend é a interface comum entre brute e kdtree.
type Backend interface {
	Decide(q [vec.Dim]float32) (bool, float32)
}

func main() {
	dataDir := os.Getenv("DATA_DIR")
	if dataDir == "" {
		dataDir = "data"
	}
	backendName := os.Getenv("KNN_BACKEND")
	if backendName == "" {
		backendName = "brute"
	}

	log.Printf("carregando índice de %s...", dataDir)
	index, err := knn.Load(dataDir)
	if err != nil {
		log.Fatalf("knn.Load: %v", err)
	}
	defer index.Close()
	log.Printf("dataset carregado: %d vetores", index.N)

	var backend Backend
	switch backendName {
	case "brute":
		backend = index
		log.Printf("backend: brute force")
	case "kdtree":
		t0 := time.Now()
		log.Printf("construindo KDTree (pode demorar ~5-10s)...")
		backend = knn.BuildKDTree(index)
		log.Printf("KDTree pronto em %s", time.Since(t0).Round(time.Millisecond))
	case "hnsw":
		hnswDir := os.Getenv("HNSW_DIR")
		if hnswDir == "" {
			hnswDir = dataDir + "/hnsw"
		}
		t0 := time.Now()
		log.Printf("carregando HNSW de %s via mmap...", hnswDir)
		loaded, err := hnsw.Load(hnswDir, index)
		if err != nil {
			log.Fatalf("hnsw.Load: %v (rode `buildhnsw` primeiro)", err)
		}
		efSearch := 50
		if s := os.Getenv("HNSW_EF_SEARCH"); s != "" {
			if v, err := strconv.Atoi(s); err == nil && v > 0 {
				efSearch = v
			}
		}
		backend = &hnswBackend{li: loaded, efSearch: efSearch}
		log.Printf("HNSW pronto em %s (topLevel=%d, M=%d, efSearch=%d)",
			time.Since(t0).Round(time.Millisecond), loaded.TopLevel, loaded.M, efSearch)
	default:
		log.Fatalf("KNN_BACKEND desconhecido: %s", backendName)
	}

	port := os.Getenv("PORT")
	if port == "" {
		port = defaultPort
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/ready", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"ready":true}`))
	})

	mux.HandleFunc("/fraud-score", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		var p vec.Payload
		if err := json.NewDecoder(r.Body).Decode(&p); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		q := vec.Vectorize(&p)
		approved, score := backend.Decide(q)

		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		buf := make([]byte, 0, 48)
		buf = append(buf, `{"approved":`...)
		if approved {
			buf = append(buf, "true"...)
		} else {
			buf = append(buf, "false"...)
		}
		buf = append(buf, `,"fraud_score":`...)
		buf = appendFloat(buf, score)
		buf = append(buf, '}')
		w.Write(buf)
	})

	log.Printf("listen :%s", port)
	srv := &http.Server{
		Addr:    ":" + port,
		Handler: mux,
	}
	if err := srv.ListenAndServe(); err != nil {
		log.Fatal(err)
	}
}

// hnswBackend adapta hnsw.LoadedIndex à interface Backend, passando
// efSearch fixo (configurável via env no startup).
type hnswBackend struct {
	li       *hnsw.LoadedIndex
	efSearch int
}

func (h *hnswBackend) Decide(q [vec.Dim]float32) (bool, float32) {
	return h.li.HNSW.Decide(q, h.efSearch)
}

func appendFloat(buf []byte, f float32) []byte {
	switch {
	case f == 0:
		return append(buf, "0.0"...)
	case f == 0.2:
		return append(buf, "0.2"...)
	case f == 0.4:
		return append(buf, "0.4"...)
	case f == 0.6:
		return append(buf, "0.6"...)
	case f == 0.8:
		return append(buf, "0.8"...)
	case f == 1:
		return append(buf, "1.0"...)
	}
	return append(buf, "0.0"...)
}
