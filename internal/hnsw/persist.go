// Persistência do HNSW em disco.
//
// FORMATO (todos little-endian):
//
//	hnsw/meta.bin
//	  4   uint32   magic 0x484e5357 ("HNSW")
//	  4   uint32   version (1)
//	  4   int32    N (número de nós)
//	  4   int32    Dim (14)
//	  4   int32    M
//	  4   int32    Mmax0
//	  4   int32    EfConstruction
//	  4   int32    topLevel
//	  4   uint32   entry
//	  4   int32    numLayers
//
//	hnsw/levels.bin
//	  N bytes (int8 cada)
//
//	hnsw/layer_<N>_nodes.bin  (omitido pra layer 0)
//	  k uint32 (k = número de nós nessa camada)
//
//	hnsw/layer_<N>_offsets.bin
//	  (k+1) int32
//
//	hnsw/layer_<N>_edges.bin
//	  edges_count uint32
//
// No runtime, todos esses arquivos são mmap'd read-only. O acesso vira
// page cache compartilhado — não conta como RSS no container.

package hnsw

import (
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"unsafe"

	"github.com/anjogal/rinha-2026-go/internal/knn"
)

const (
	magicNumber = 0x484e5357 // "HNSW"
	formatVer   = 1
)

// Save serializa o estado do builder achatando em CSR e escrevendo nos
// arquivos. Cria o diretório se não existir.
func (b *Builder) Save(dir string) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}

	N := b.base.N
	numLayers := int(b.topLevel) + 1

	// meta
	metaPath := filepath.Join(dir, "meta.bin")
	mf, err := os.Create(metaPath)
	if err != nil {
		return err
	}
	be := binary.LittleEndian
	buf := make([]byte, 4*9+4)
	be.PutUint32(buf[0:], magicNumber)
	be.PutUint32(buf[4:], formatVer)
	be.PutUint32(buf[8:], uint32(N))
	be.PutUint32(buf[12:], uint32(Dim))
	be.PutUint32(buf[16:], uint32(b.M))
	be.PutUint32(buf[20:], uint32(b.Mmax0))
	be.PutUint32(buf[24:], uint32(b.EfConstruction))
	be.PutUint32(buf[28:], uint32(int32(b.topLevel)))
	be.PutUint32(buf[32:], b.entry)
	be.PutUint32(buf[36:], uint32(numLayers))
	if _, err := mf.Write(buf); err != nil {
		mf.Close()
		return err
	}
	mf.Close()

	// levels
	levelsPath := filepath.Join(dir, "levels.bin")
	lf, err := os.Create(levelsPath)
	if err != nil {
		return err
	}
	// int8 → byte direto
	lbuf := make([]byte, len(b.levels))
	for i, v := range b.levels {
		lbuf[i] = byte(v)
	}
	if _, err := lf.Write(lbuf); err != nil {
		lf.Close()
		return err
	}
	lf.Close()

	// camadas
	for layer := int8(0); layer <= b.topLevel; layer++ {
		if err := b.saveLayer(dir, layer); err != nil {
			return fmt.Errorf("layer %d: %w", layer, err)
		}
	}
	return nil
}

func (b *Builder) saveLayer(dir string, layer int8) error {
	var nodes []uint32
	var nbrsOf func(uint32) []uint32

	if layer == 0 {
		// Densa: nodes = todos [0..N).
		nodes = nil
		nbrsOf = func(n uint32) []uint32 { return b.layer0[n] }
	} else {
		m := b.upper[layer-1]
		nodes = make([]uint32, 0, len(m))
		for k := range m {
			nodes = append(nodes, k)
		}
		// Ordena pra ter ordem estável (binsearch potencial, debug).
		sortUint32(nodes)
		mref := m
		nbrsOf = func(n uint32) []uint32 { return mref[n] }
	}

	count := len(nodes)
	if layer == 0 {
		count = b.base.N
	}

	// offsets + edges (achatamento CSR).
	offsets := make([]int32, count+1)
	var totalEdges int64
	for i := 0; i < count; i++ {
		var id uint32
		if layer == 0 {
			id = uint32(i)
		} else {
			id = nodes[i]
		}
		totalEdges += int64(len(nbrsOf(id)))
		offsets[i+1] = int32(totalEdges)
	}
	edges := make([]uint32, totalEdges)
	for i := 0; i < count; i++ {
		var id uint32
		if layer == 0 {
			id = uint32(i)
		} else {
			id = nodes[i]
		}
		copy(edges[offsets[i]:offsets[i+1]], nbrsOf(id))
	}

	prefix := fmt.Sprintf("layer_%d_", layer)

	if nodes != nil {
		if err := writeUint32Slice(filepath.Join(dir, prefix+"nodes.bin"), nodes); err != nil {
			return err
		}
	}
	if err := writeInt32Slice(filepath.Join(dir, prefix+"offsets.bin"), offsets); err != nil {
		return err
	}
	if err := writeUint32Slice(filepath.Join(dir, prefix+"edges.bin"), edges); err != nil {
		return err
	}
	return nil
}

func writeUint32Slice(path string, s []uint32) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	buf := make([]byte, len(s)*4)
	be := binary.LittleEndian
	for i, v := range s {
		be.PutUint32(buf[i*4:], v)
	}
	_, err = f.Write(buf)
	return err
}

func writeInt32Slice(path string, s []int32) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	buf := make([]byte, len(s)*4)
	be := binary.LittleEndian
	for i, v := range s {
		be.PutUint32(buf[i*4:], uint32(v))
	}
	_, err = f.Write(buf)
	return err
}

// LoadIndex carrega HNSW de um diretório com mmap. Vetores base mmap separado.
//
// Mantém referências aos byte slices mmap'd internamente; chamar Close
// libera todos.
type LoadedIndex struct {
	*HNSW
	mmaps [][]byte // pra liberação
}

// Load mapeia todos os arquivos do diretório como CSR read-only.
func Load(dir string, base *knn.Index) (*LoadedIndex, error) {
	// meta
	metaBytes, err := os.ReadFile(filepath.Join(dir, "meta.bin"))
	if err != nil {
		return nil, fmt.Errorf("read meta: %w", err)
	}
	if len(metaBytes) < 40 {
		return nil, fmt.Errorf("meta truncated: %d bytes", len(metaBytes))
	}
	be := binary.LittleEndian
	if be.Uint32(metaBytes[0:]) != magicNumber {
		return nil, fmt.Errorf("magic mismatch (expected HNSW)")
	}
	if be.Uint32(metaBytes[4:]) != formatVer {
		return nil, fmt.Errorf("version mismatch: got %d", be.Uint32(metaBytes[4:]))
	}
	N := int(be.Uint32(metaBytes[8:]))
	dim := int(be.Uint32(metaBytes[12:]))
	M := int(be.Uint32(metaBytes[16:]))
	Mmax0 := int(be.Uint32(metaBytes[20:]))
	efC := int(be.Uint32(metaBytes[24:]))
	topLevel := int8(int32(be.Uint32(metaBytes[28:])))
	entry := be.Uint32(metaBytes[32:])
	numLayers := int(be.Uint32(metaBytes[36:]))

	if dim != Dim {
		return nil, fmt.Errorf("dim mismatch: file=%d code=%d", dim, Dim)
	}
	if N != base.N {
		return nil, fmt.Errorf("N mismatch: hnsw=%d base=%d", N, base.N)
	}

	h := &HNSW{
		M:              M,
		Mmax0:          Mmax0,
		EfConstruction: efC,
		Base:           base,
		Entry:          entry,
		TopLevel:       topLevel,
		Layers:         make([]layerCSR, numLayers),
	}

	var allMmaps [][]byte

	// levels
	lvlBytes, err := mmapRead(filepath.Join(dir, "levels.bin"))
	if err != nil {
		return nil, fmt.Errorf("mmap levels: %w", err)
	}
	allMmaps = append(allMmaps, lvlBytes)
	if len(lvlBytes) != N {
		return nil, fmt.Errorf("levels.bin size mismatch: %d != N=%d", len(lvlBytes), N)
	}
	// reinterpret []byte → []int8 sem cópia
	h.Levels = unsafe.Slice((*int8)(unsafe.Pointer(&lvlBytes[0])), N)

	// camadas
	for layer := 0; layer < numLayers; layer++ {
		prefix := fmt.Sprintf("layer_%d_", layer)

		var nodes []uint32
		if layer > 0 {
			nb, err := mmapRead(filepath.Join(dir, prefix+"nodes.bin"))
			if err != nil {
				return nil, fmt.Errorf("mmap %snodes: %w", prefix, err)
			}
			allMmaps = append(allMmaps, nb)
			nodes = bytesToUint32(nb)
		}

		ofb, err := mmapRead(filepath.Join(dir, prefix+"offsets.bin"))
		if err != nil {
			return nil, fmt.Errorf("mmap %soffsets: %w", prefix, err)
		}
		allMmaps = append(allMmaps, ofb)
		offsets := bytesToInt32(ofb)

		eb, err := mmapRead(filepath.Join(dir, prefix+"edges.bin"))
		if err != nil {
			return nil, fmt.Errorf("mmap %sedges: %w", prefix, err)
		}
		allMmaps = append(allMmaps, eb)
		edges := bytesToUint32(eb)

		lc := layerCSR{
			Nodes:   nodes,
			Offsets: offsets,
			Edges:   edges,
		}
		lc.buildIdxOf()
		h.Layers[layer] = lc
	}

	return &LoadedIndex{HNSW: h, mmaps: allMmaps}, nil
}

// Close libera todos os mmaps. Não toca no base (caller é dono).
func (li *LoadedIndex) Close() error {
	for _, b := range li.mmaps {
		if err := munmap(b); err != nil {
			return err
		}
	}
	return nil
}

// helpers para reinterpretar bytes mmap'd como slices tipados.

func bytesToUint32(b []byte) []uint32 {
	if len(b) == 0 {
		return nil
	}
	if len(b)%4 != 0 {
		panic("bytesToUint32: length not multiple of 4")
	}
	return unsafe.Slice((*uint32)(unsafe.Pointer(&b[0])), len(b)/4)
}

func bytesToInt32(b []byte) []int32 {
	if len(b) == 0 {
		return nil
	}
	if len(b)%4 != 0 {
		panic("bytesToInt32: length not multiple of 4")
	}
	return unsafe.Slice((*int32)(unsafe.Pointer(&b[0])), len(b)/4)
}

// sort manual pra uint32 (evita reflection do sort.Slice no hot offline path).
func sortUint32(s []uint32) {
	if len(s) < 2 {
		return
	}
	quicksort32(s, 0, len(s)-1)
}

func quicksort32(s []uint32, lo, hi int) {
	if lo >= hi {
		return
	}
	pivot := s[(lo+hi)/2]
	i, j := lo, hi
	for i <= j {
		for s[i] < pivot {
			i++
		}
		for s[j] > pivot {
			j--
		}
		if i <= j {
			s[i], s[j] = s[j], s[i]
			i++
			j--
		}
	}
	quicksort32(s, lo, j)
	quicksort32(s, i, hi)
}
