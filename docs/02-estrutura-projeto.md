# 02 — Estrutura do projeto

Layout segue convenção Go padrão.

```
rinha-2026-go/
├── go.mod                          # módulo + deps (zero deps externas)
├── cmd/                            # entry points (binários executáveis)
│   ├── preprocess/main.go         # references.json.gz → vectors.bin + labels.bin
│   └── api/main.go                # servidor HTTP
├── internal/                       # código não-exportável
│   ├── vec/vectorize.go           # payload struct + Vectorize()
│   └── knn/
│       ├── loader.go              # mmap dos .bin
│       ├── mmap_unix.go           # syscall.Mmap (build tag linux/darwin)
│       └── brute.go               # KNN brute force tight loop
├── docker/
│   ├── Dockerfile                 # multi-stage, imagem final scratch
│   └── nginx.conf
├── docker-compose.yml
├── docs/                          # documentação em PT
└── data/                          # vectors.bin, labels.bin (gitignore)
```

## Convenção: `cmd/` vs `internal/`

- **`cmd/<nome>/main.go`** = binários standalone. Cada um vira um executável (`go build ./cmd/api` → `api`).
- **`internal/`** = packages reutilizáveis APENAS dentro deste módulo. Go restringe externamente — outro projeto não pode importar `github.com/.../internal/knn`. Isso protege a API interna de mudar sem aviso.
- **`pkg/`** (não usamos aqui) = packages expostos para outros projetos.

## Formato dos arquivos binários

### `vectors.bin`

Layout: 3.000.000 vetores × 14 dimensões × 4 bytes = **160 MB**.

```
offset 0:      [v0_d0, v0_d1, ..., v0_d13]  (14 × 4 = 56 bytes)
offset 56:     [v1_d0, v1_d1, ..., v1_d13]
offset 112:    [v2_d0, ...]
...
```

- **Little-endian**: convenção x86_64 e arm64 (idêntico ao NumPy default).
- **`float32`** (4 bytes): suficiente pra precisão de [0, 1].
- **Linha-a-linha** (row-major): consistente com NumPy `(N, 14)`.

Mapeável via `mmap`. Reinterpretado como `[]float32` sem cópia:

```go
floatsPtr := (*float32)(unsafe.Pointer(&vecMem[0]))
floats := unsafe.Slice(floatsPtr, n*Dim)
```

### `labels.bin`

Layout: 3.000.000 bytes (1 por registro). Total: **3 MB**.

```
offset i: 0 (legit) ou 1 (fraud)
```

`byte` (= `uint8`) ocupa 1 byte. `bool` em Go também é 1 byte, mas `byte` é mais explícito.

### Por que não pickle/JSON/Parquet?

- **JSON**: ~280MB descompactado, parser lento.
- **Pickle**: específico Python, inutil em Go.
- **Parquet**: ótimo formato, mas requer biblioteca pesada (~20MB dep). Overkill.
- **NumPy `.npy`**: formato simples mas tem header de 80+ bytes que precisa ser parseado. Possível mas chato em Go.
- **Custom .bin**: zero overhead, fácil de mapear, idêntico ao layout em memória.

Trade-off: nosso `.bin` é específico do projeto. Sem schema embedded. Tudo bem — o programa que escreveu também é o que lê.

## Build

```bash
# Compilar todos os binários
go build -o bin/preprocess ./cmd/preprocess
go build -o bin/api        ./cmd/api

# Otimizado para distribuir (strip debug, sem CGO)
CGO_ENABLED=0 go build -ldflags="-s -w" -o bin/api ./cmd/api
```

`-ldflags="-s -w"`:
- `-s`: strip table de símbolos.
- `-w`: strip debug info DWARF.

Resultado: binário ~30% menor.

`CGO_ENABLED=0`: forçar Go puro, sem dep de glibc. Permite imagem Docker `scratch`.

## Dependências externas

`go.mod`:

```
module github.com/anjogal/rinha-2026-go
go 1.23
```

**Zero deps externas**. Tudo da stdlib:

- `net/http` (servidor)
- `encoding/json` (parser)
- `syscall` (mmap)
- `unsafe` (reinterpret byte→float32)
- `compress/gzip` (descomprime dataset)

Comentário: HNSW vai exigir dep externa (v3). Por ora, zero deps é deliciosamente simples.

## Próximo

[03-implementacao-v1-brute.md](./03-implementacao-v1-brute.md) — código linha-a-linha.
