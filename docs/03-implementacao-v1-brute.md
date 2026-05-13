# 03 — Implementação v1: brute force + mmap

Walkthrough completo do código. Cada decisão explicada.

## `cmd/preprocess/main.go`

Lê `references.json.gz` e gera `vectors.bin` + `labels.bin`. Roda uma vez antes de subir a API.

### Streaming decode

```go
dec := json.NewDecoder(gzr)
if tok, err := dec.Token(); err != nil || tok != json.Delim('[') {
    log.Fatalf(...)
}
for dec.More() {
    var rec Record
    dec.Decode(&rec)
    // escreve no .bin
}
```

`json.NewDecoder` permite **streaming**: lê o array de cima pra baixo, processa registro a registro. Não carrega 3M registros em RAM antes de gravar.

`dec.Token()` consome um token de cada vez. `'['` abre o array; depois cada chamada `dec.Decode(&rec)` consome um objeto.

### Buffers reutilizados

```go
rowBuf := make([]byte, dim*4)
lblBuf := make([]byte, 1)
for ... {
    // popula rowBuf
    vecOut.Write(rowBuf)
    // popula lblBuf
    lblOut.Write(lblBuf)
}
```

Em Go, alocações no hot loop **pressionam o GC**. Reutilizar buffers fixos elimina isso. 3M iterações × 0 alocações = GC quieto.

### Conversão float64 → float32

JSON usa `float64` (padrão `json.Number` decoding). Convertemos pra `float32` ao escrever:

```go
bits := math.Float32bits(float32(v))
binary.LittleEndian.PutUint32(rowBuf[j*4:], bits)
```

`Float32bits` → IEEE 754 representação binária. `PutUint32` escreve em little-endian.

## `internal/vec/vectorize.go`

Recebe `*Payload` (ponteiro pra struct), retorna `[14]float32` (array fixo).

### Struct para parser JSON

```go
type Payload struct {
    Transaction struct {
        Amount       float32 `json:"amount"`
        ...
    } `json:"transaction"`
    ...
    LastTransaction *struct { ... } `json:"last_transaction"`
}
```

`encoding/json` mapeia campos por tag `json:"..."`. Campos não declarados são ignorados silenciosamente.

**`*struct{}` pra `last_transaction`**: ponteiro permite `nil` quando o JSON tem `"last_transaction": null`. `struct{}` direto não distinguiria de `{}`.

### Sem alocação no heap

```go
func Vectorize(p *Payload) [Dim]float32 {
    var v [Dim]float32
    // popula v
    return v
}
```

`[14]float32` é **array fixo**, alocado na stack. Sem `make`, sem heap, sem GC. Retornado por valor — Go copia os 56 bytes diretamente.

### `time.Parse`

```go
requested, _ := time.Parse(time.RFC3339, p.Transaction.RequestedAt)
```

Format constant `time.RFC3339` cobre o formato ISO 8601 (`2026-03-11T18:45:53Z`). Strings com `Z` final são aceitas direto (UTC).

### Detalhe: weekday

Go: Sunday=0, Monday=1, ..., Saturday=6.
Rinha pede: Monday=0, ..., Sunday=6.

Conversão:

```go
dow := int(requested.Weekday())
dow = (dow + 6) % 7
```

`(Sun=0 + 6) % 7 = 6` ✓ (domingo vira 6)
`(Mon=1 + 6) % 7 = 0` ✓

## `internal/knn/loader.go`

Carrega os `.bin` via mmap.

### syscall.Mmap

```go
syscall.Mmap(int(f.Fd()), 0, int(size), syscall.PROT_READ, syscall.MAP_PRIVATE)
```

Parâmetros:

- `f.Fd()` — file descriptor do arquivo aberto.
- `0` — offset (do início).
- `int(size)` — tamanho a mapear (arquivo inteiro).
- `PROT_READ` — read-only (sem PROT_WRITE).
- `MAP_PRIVATE` — modificações ficam só no processo (não voltam ao arquivo). Como `PROT_READ` impede escrita, esse flag é apenas convenção.

Retorna `[]byte` apontando pra região mapeada.

### Reinterpretação byte → float32

```go
floatsPtr := (*float32)(unsafe.Pointer(&vecMem[0]))
floats := unsafe.Slice(floatsPtr, n*Dim)
```

Zero cópia. O `[]float32` literalmente compartilha a mesma memória do `[]byte`. Operações no slice escrevem direto na região mmap (mas como é `PROT_READ`, qualquer escrita causaria SIGSEGV — nosso código só lê).

`unsafe.Slice` foi introduzido em Go 1.17, mais limpo que o antigo `*(*[]float32)(unsafe.Pointer(&sliceHeader))`.

### Build tag

```go
//go:build linux || darwin
```

O arquivo `mmap_unix.go` só compila em Linux/macOS. Se um dia precisasse Windows, faríamos um `mmap_windows.go` com `syscall.CreateFileMapping`.

## `internal/knn/brute.go`

Distância Euclidiana brute force.

### Top-K com array simples (não heap)

```go
var topDist [K]float32
var topIdx [K]int
for i := range topDist {
    topDist[i] = 1<<31 - 1 // grande
}
```

Para K = 5, busca linear no array é mais rápido que `container/heap`:

- Acessos diretos a memória contígua (cache-friendly).
- Sem ponteiros, sem indireção.
- Tamanho conhecido em tempo de compilação.

```go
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
```

A cada iteração do loop principal: O(K) pra encontrar o maior atual. Total: O(N·K) = 3M × 5 = 15M ops. Em Python isso seria devastador; em Go compilado, ~15ms.

### Loop unrolled à mão

```go
d0 := vectors[off+0] - q[0]
d1 := vectors[off+1] - q[1]
...
d13 := vectors[off+13] - q[13]
dist := d0*d0 + d1*d1 + ... + d13*d13
```

Por que escrever os 14 termos? Três razões:

1. **Auto-vectorization**: o compilador Go reconhece o padrão SIMD-friendly mais facilmente que um loop genérico.
2. **Sem bounds-checking interno**: indexação direta `vectors[off+N]` é mais rápida que `vectors[off+j]` em loop (Go remove bounds check quando consegue provar).
3. **Cache-friendly**: os 14 floats consecutivos cabem em 1-2 cache lines (56 bytes em CLs de 64 bytes).

Em prática, o ganho do unroll é modesto (~5-10%), mas explicita a intenção.

### Por que `1<<31 - 1` em vez de `math.MaxFloat32`?

`math.MaxFloat32 ≈ 3.4 × 10^38`, perfeito.

`1<<31 - 1 = 2147483647`, que é o maior `int32`. Convertido pra `float32`, vira ~`2.15 × 10^9`. Suficiente porque distâncias entre vetores em `[0, 1]^14` ficam entre 0 e 14 (Euclidiana ao quadrado). 2 bilhões está infinitamente longe de 14.

Razão prática: `math.MaxFloat32` exigiria import `math`. Esse arquivo já não importa nada além do package local.

## `cmd/api/main.go`

### `http.ServeMux` em vez de framework

```go
mux := http.NewServeMux()
mux.HandleFunc("/ready", ...)
mux.HandleFunc("/fraud-score", ...)
http.ListenAndServe(":8080", mux)
```

Stdlib net/http é suficiente. Frameworks como Gin/Echo/Fiber adicionariam ~5MB ao binário e overhead de roteamento. Não vale pra 2 endpoints.

Go 1.22+ tem mux melhorado com pattern matching de métodos (`POST /fraud-score`). Usamos a forma compatível com versões anteriores.

### Resposta JSON manual

```go
buf := make([]byte, 0, 48)
buf = append(buf, `{"approved":`...)
if approved { buf = append(buf, "true"...) } else { buf = append(buf, "false"...) }
buf = append(buf, `,"fraud_score":`...)
buf = appendFloat(buf, score)
buf = append(buf, '}')
w.Write(buf)
```

`encoding/json.Marshal` faria reflection. Para um JSON super conhecido (2 campos), construir manualmente é ~3× mais rápido e zero alocação extra.

`appendFloat` usa switch hardcoded em 6 valores (`0.0, 0.2, 0.4, 0.6, 0.8, 1.0`) porque com K=5 esses são os únicos valores possíveis de `fraud_score`.

### Sem framework de log estruturado

```go
log.Printf("carregando índice de %s...", dataDir)
```

`log.Printf` é stdlib. Suficiente pra debug local. Em produção, considere `slog` (estruturado, vem do Go 1.21+).

## Próxima

[04-docker-infra.md](./04-docker-infra.md) — empacotando em Docker + nginx.
