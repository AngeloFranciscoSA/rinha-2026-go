# 01 — Por que Go nesse problema

Python já tinha v3 HNSW com p99 < 1ms — performance não era o problema. O problema era **memória**. Esse documento explica por que Go resolve o que Python não conseguiu.

## Memória — o gargalo Python

Cada processo Python carrega:

| Componente | Memória |
|---|---:|
| Python interpreter | ~30MB |
| `numpy`/`sklearn`/`hnswlib` imports | ~150MB |
| Dataset 3M × 14 float32 | 160MB |
| Index HNSW M=8 | ~250MB |
| **Total** | **~590MB** |

Rinha limite: **350MB total** entre nginx + 2 instâncias. Python estoura sozinho.

## O que Go faz diferente

### 1. Runtime mínimo

Go binário estático = **~10MB total**. Inclui runtime, GC, scheduler. Não precisa baixar libs em runtime. Sem CGO, nem libc.

```
binário Go (statified, stripped):  ~10MB
```

vs Python:

```
Python 3.12 + numpy + sklearn + hnswlib + fastapi: ~250MB
```

Economia: **240MB por processo**. Multiplicado por 2 instâncias: **480MB economizados**.

### 2. mmap compartilhado entre processos

```go
data, _ := syscall.Mmap(fd, 0, size, PROT_READ, MAP_PRIVATE)
```

O kernel mapeia o arquivo no espaço de endereços. **Múltiplos processos mapeando o mesmo arquivo compartilham as mesmas páginas físicas** via page cache do kernel.

Em Python isso também é possível com `np.load(mmap_mode='r')`. Mas o cgroup do Docker contabiliza diferente: a sklearn KDTree copia internamente os 160MB, dobrando o uso real.

Em Go, ficamos com o slice `[]float32` apontado direto pra região mmap, **sem cópia em nenhum lugar**. O cgroup só vê o que tocamos ativamente.

### 3. Sem GIL, sem overhead async

Em Python:

- Threads competem por GIL → sem paralelismo real.
- `asyncio` ajuda I/O, não CPU.
- `multiprocessing` paraleliza CPU mas multiplica memória.

Em Go:

- Goroutines = paralelismo real, M:N scheduler.
- Cada goroutine custa ~2KB de stack inicial.
- `net/http` já lança goroutine por request por padrão.

Pra Rinha (1 CPU), paralelismo intenso não importa muito. Mas a ausência de GIL torna a programação concorrente trivial.

### 4. Compilação AOT vs interpretação JIT

Python é **interpretado** com bytecode. NumPy salva a situação delegando pra C, mas overhead de FFI (calling convention C→Python→C) custa microsegundos por chamada.

Go compila pra assembly direto. Loop tight de 14 multiplicações + soma vira ~14 instruções SIMD-friendly. Em Python puro seria ~150 instruções de bytecode interpretadas.

### 5. Layout de memória previsível

```go
// internal/knn/loader.go
floatsPtr := (*float32)(unsafe.Pointer(&vecMem[0]))
floats := unsafe.Slice(floatsPtr, n*Dim)
```

Reinterpreta o `[]byte` do mmap como `[]float32` **sem cópia**. O slice aponta diretamente pra região do kernel.

Em Python a equivalência seria `np.frombuffer` — também sem cópia, mas o overhead de qualquer operação acima envolve PyObject wrapping, refcount, etc.

## Trade-offs Go

| Vantagem | Custo |
|---|---|
| Pouca RAM | Sem ecossistema científico (não há `sklearn` em Go) |
| Compilação rápida | Erros de tipo mais verbosos |
| Goroutines simples | GC ainda existe (mas tunável, baixo overhead) |
| Static binary | Sem REPL (não dá pra "brincar no Jupyter") |
| Distribuição trivial | Iteração lenta vs Python |

## Por que NÃO Rust pra essa Rinha

| Critério | Vencedor |
|---|---|
| Performance | Rust (~10-20% mais rápido) |
| Memória | Empate (~10MB binário) |
| Cabe em 350MB | ambos |
| Tempo de implementação | Go ganha (~3× mais rápido) |
| Aprendizado | depende — vem de Python, Go é mais próximo |

Pra Rinha: Go satura `+3000` em latência do mesmo jeito que Rust. Ganho de Rust é marginal.

## Conclusão

Go é a escolha quando:

1. Precisa caber em pouca RAM (compilados leves).
2. Mantém código simples (sem lifetimes/borrow checker).
3. Quer transição razoável vindo de linguagens com GC.

Pra essa Rinha específica, **Python era inviável**, **Rust era over-engineering**, **Go encaixou**.
