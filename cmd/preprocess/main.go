// preprocess lê references.json.gz e produz dois arquivos binários:
//
//	vectors.bin → 3M × 14 × float32 = 168 MB (layout linha-a-linha)
//	labels.bin  → 3M × uint8        =   3 MB (0=legit, 1=fraud)
//
// Esses formatos:
//   - são densos (sem overhead de JSON ou nbformat numpy)
//   - podem ser mapeados via mmap entre múltiplos processos (kernel
//     compartilha as páginas físicas — não duplica em RAM)
//   - permitem leitura random instantânea: offset = i*14*4
//
// Uso:
//
//	go run ./cmd/preprocess /path/to/references.json.gz
package main

import (
	"compress/gzip"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"math"
	"os"
	"path/filepath"
	"time"
)

const (
	dim         = 14
	dataDir     = "data"
	vectorsFile = "vectors.bin"
	labelsFile  = "labels.bin"
)

// Record corresponde ao formato JSON do dataset oficial:
//
//	{ "vector": [0.04, ...], "label": "fraud" | "legit" }
type Record struct {
	Vector []float64 `json:"vector"` // float64 no JSON, vamos converter pra float32
	Label  string    `json:"label"`
}

func main() {
	if len(os.Args) != 2 {
		log.Fatalf("uso: %s /path/to/references.json.gz", os.Args[0])
	}
	src := os.Args[1]

	if err := os.MkdirAll(dataDir, 0o755); err != nil {
		log.Fatal(err)
	}

	t0 := time.Now()
	log.Printf("lendo %s...", src)

	f, err := os.Open(src)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()

	gzr, err := gzip.NewReader(f)
	if err != nil {
		log.Fatal(err)
	}
	defer gzr.Close()

	// Streaming decode: ler o array de cima pra baixo, escrever os binários
	// conforme avança. Evita carregar 3M registros em RAM antes de gravar.
	dec := json.NewDecoder(gzr)

	// Espera o '[' inicial.
	if tok, err := dec.Token(); err != nil || tok != json.Delim('[') {
		log.Fatalf("formato inesperado: token=%v err=%v", tok, err)
	}

	vecOut, err := os.Create(filepath.Join(dataDir, vectorsFile))
	if err != nil {
		log.Fatal(err)
	}
	defer vecOut.Close()

	lblOut, err := os.Create(filepath.Join(dataDir, labelsFile))
	if err != nil {
		log.Fatal(err)
	}
	defer lblOut.Close()

	// Buffers reutilizados pra evitar alocação por record.
	rowBuf := make([]byte, dim*4)
	lblBuf := make([]byte, 1)
	count := 0
	fraudCount := 0

	for dec.More() {
		var rec Record
		if err := dec.Decode(&rec); err != nil {
			log.Fatalf("decode record %d: %v", count, err)
		}
		if len(rec.Vector) != dim {
			log.Fatalf("record %d: dim=%d, esperava %d", count, len(rec.Vector), dim)
		}

		// Escreve 14 float32s em little-endian, mesma ordem que numpy.save.
		for j, v := range rec.Vector {
			bits := math.Float32bits(float32(v))
			binary.LittleEndian.PutUint32(rowBuf[j*4:], bits)
		}
		if _, err := vecOut.Write(rowBuf); err != nil {
			log.Fatal(err)
		}

		if rec.Label == "fraud" {
			lblBuf[0] = 1
			fraudCount++
		} else {
			lblBuf[0] = 0
		}
		if _, err := lblOut.Write(lblBuf); err != nil {
			log.Fatal(err)
		}

		count++
		if count%500_000 == 0 {
			log.Printf("  %d records...", count)
		}
	}

	// Espera o ']' final.
	if _, err := dec.Token(); err != nil && err != io.EOF {
		log.Fatalf("token final: %v", err)
	}

	log.Printf("concluído em %s", time.Since(t0).Round(time.Millisecond))
	log.Printf("  records:     %d", count)
	log.Printf("  fraude rate: %.2f%%", float64(fraudCount)/float64(count)*100)
	log.Printf("  %s: %s", vectorsFile, humanSize(int64(count*dim*4)))
	log.Printf("  %s:  %s", labelsFile, humanSize(int64(count)))
}

func humanSize(b int64) string {
	const k = 1024
	if b < k {
		return fmt.Sprintf("%d B", b)
	}
	if b < k*k {
		return fmt.Sprintf("%.1f KB", float64(b)/k)
	}
	return fmt.Sprintf("%.1f MB", float64(b)/k/k)
}
