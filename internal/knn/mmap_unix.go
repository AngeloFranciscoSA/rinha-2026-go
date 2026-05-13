//go:build linux || darwin

package knn

import "syscall"

// mmapRead mapeia o arquivo inteiro em modo read-only (MAP_PRIVATE).
// MAP_PRIVATE significa que mudanças (se houvesse) não voltariam ao
// arquivo. Como abrimos PROT_READ, isso não importa, mas é o seguro.
func mmapRead(path string) ([]byte, error) {
	f, size, err := openSized(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return syscall.Mmap(int(f.Fd()), 0, int(size), syscall.PROT_READ, syscall.MAP_PRIVATE)
}

func munmap(b []byte) error {
	return syscall.Munmap(b)
}
