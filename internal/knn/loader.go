// Package knn carrega os arquivos binários gerados por cmd/preprocess
// e expõe busca KNN.
//
// Memória: usamos mmap (golang.org/x/exp/mmap) — o arquivo é mapeado
// no espaço de endereços do processo SEM cópia. Vários processos
// rodando no mesmo host compartilham as MESMAS páginas físicas via o
// page cache do kernel. Crucial para caber em 350MB com 2 instâncias.
package knn

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"unsafe"
)

const Dim = 14

// Index encapsula os dois arquivos memmáveis.
type Index struct {
	N       int       // número de vetores
	Vectors []float32 // shape (N*Dim,) — linha-a-linha
	Labels  []byte    // shape (N,) — 0=legit, 1=fraud

	// Para liberar mmap explicitamente se necessário.
	vecMem []byte
	lblMem []byte
}

// Load mapeia vectors.bin e labels.bin em memória.
//
// Não é seguro chamar Close enquanto há goroutines lendo Vectors/Labels.
// Como o programa só fecha no shutdown, não nos preocupamos com isso.
func Load(dataDir string) (*Index, error) {
	vecPath := filepath.Join(dataDir, "vectors.bin")
	lblPath := filepath.Join(dataDir, "labels.bin")

	vecMem, err := mmapRead(vecPath)
	if err != nil {
		return nil, fmt.Errorf("mmap vectors: %w", err)
	}
	lblMem, err := mmapRead(lblPath)
	if err != nil {
		return nil, fmt.Errorf("mmap labels: %w", err)
	}

	if len(vecMem)%(Dim*4) != 0 {
		return nil, fmt.Errorf("vectors.bin tamanho inválido: %d bytes", len(vecMem))
	}
	n := len(vecMem) / (Dim * 4)
	if len(lblMem) != n {
		return nil, fmt.Errorf("labels.bin tamanho %d != n=%d", len(lblMem), n)
	}

	// Reinterpreta []byte como []float32 sem cópia. unsafe é o caminho
	// idiomático Go pra fazer cast de slice de bytes pra slice de outro
	// tipo numérico. Funciona porque float32 é little-endian na maioria
	// dos hosts modernos (x86_64, arm64) e nós escrevemos com
	// LittleEndian.PutUint32 no preprocess.
	floatsPtr := (*float32)(unsafe.Pointer(&vecMem[0]))
	floats := unsafe.Slice(floatsPtr, n*Dim)

	return &Index{
		N:       n,
		Vectors: floats,
		Labels:  lblMem,
		vecMem:  vecMem,
		lblMem:  lblMem,
	}, nil
}

func (ix *Index) Close() error {
	if err := munmap(ix.vecMem); err != nil {
		return err
	}
	return munmap(ix.lblMem)
}

// Vector retorna o vetor de índice i como um slice. Aponta direto pro
// mmap; não copia.
func (ix *Index) Vector(i int) []float32 {
	return ix.Vectors[i*Dim : (i+1)*Dim]
}

// helpers mmap — em arquivo separado por causa do build tag platform-specific.

func openSized(path string) (*os.File, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, 0, err
	}
	st, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, 0, err
	}
	return f, st.Size(), nil
}

// Mantém referência ao math import quando não usado direto (linter).
var _ = math.MaxFloat32
