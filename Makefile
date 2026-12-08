# Compiladores
CC      = gcc
MPICC   = mpicc
NVCC    = nvcc

# Flags de compilação (otimização padrão, sem vetorização agressiva ou unroll)
CFLAGS  = -O2 -Wall -Wextra -Iinclude
LDFLAGS = -lm

# Diretórios do projeto
BIN_DIR = bin
SRC_DIR = src

# Fontes comuns
COMMON_SRC = $(SRC_DIR)/common/csr_matrix.c $(SRC_DIR)/common/utils.c $(SRC_DIR)/common/env.c $(SRC_DIR)/common/rhs.c

# Executável e métodos disponíveis
METHOD_SRC = $(SRC_DIR)/methods/gauss_jacobi_seq.c
PROGRAM_SRC = $(SRC_DIR)/main.c $(COMMON_SRC) $(METHOD_SRC)
PROGRAM_BIN = $(BIN_DIR)/gauss_jacobi_seq
MATRICES = $(addprefix data/,bcsstk21.mtx memplus.mtx add20.mtx thermal2.mtx)
RHS_VECTORS = $(patsubst data/%,data/bs/%,$(MATRICES))

# Versão híbrida MPI + OpenMP
MPI_SRC = $(SRC_DIR)/main.c $(COMMON_SRC) $(SRC_DIR)/methods/gauss_jacobi_mpi_omp.c
MPI_BIN = $(BIN_DIR)/gauss_jacobi_mpi_omp

.PHONY: all mpi data dirs clean

all: $(PROGRAM_BIN)

data: $(MATRICES) $(RHS_VECTORS)

data/%.mtx: data/%.mtx.gz
	@tmp=$$(mktemp "$@.XXXXXX") && \
	trap 'rm -f "$$tmp"' EXIT && \
	gzip -dc "$<" > "$$tmp" && mv "$$tmp" "$@"

dirs:
	@mkdir -p $(BIN_DIR) output errors results

$(PROGRAM_BIN): $(PROGRAM_SRC) $(wildcard include/*.h) | dirs
	$(CC) $(CFLAGS) $(PROGRAM_SRC) -o $@ $(LDFLAGS)

mpi: $(MPI_BIN)

$(MPI_BIN): $(MPI_SRC) $(wildcard include/*.h) | dirs
	$(MPICC) $(CFLAGS) -fopenmp -DUSE_MPI $(MPI_SRC) -o $@ $(LDFLAGS)

clean:
	rm -rf $(BIN_DIR)
