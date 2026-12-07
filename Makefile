# Compiladores
CC      = gcc
MPICC   = mpicc
NVCC    = nvcc

# Detecta compilador para OpenMP GPU Offloading (NVIDIA HPC SDK ou GCC com suporte a nvptx)
HAS_NVC       := $(shell command -v nvc 2>/dev/null)
HAS_GCC_NVPTX := $(shell ls /usr/libexec/gcc/*/accel/nvptx-none/mkoffload /usr/libexec/gcc/*/*/accel/nvptx-none/mkoffload 2>/dev/null)

ifdef HAS_NVC
    OMP_GPU_CC    ?= nvc
    OMP_GPU_FLAGS ?= -O2 -mp=gpu -Iinclude
else ifneq ($(strip $(HAS_GCC_NVPTX)),)
    OMP_GPU_CC    ?= gcc
    OMP_GPU_FLAGS ?= -O2 -fopenmp -foffload-options=-fcf-protection=none -Wall -Wextra -Iinclude
else
    OMP_GPU_CC    ?= gcc
    OMP_GPU_FLAGS ?= -O2 -fopenmp -Wall -Wextra -Iinclude
endif

# Flags de compilação
CFLAGS     = -O2 -Wall -Wextra -Iinclude
MPI_FLAGS  = -O2 -fopenmp -Wall -Wextra -Iinclude
CUDA_FLAGS = -O2 -Iinclude -Xcompiler -Wall,-Wextra
LDFLAGS    = -lm

# Diretórios do projeto
BIN_DIR = bin
SRC_DIR = src

# Código comum compartilhado por todas as versões
COMMON_SRC = $(SRC_DIR)/common/csr_matrix.c $(SRC_DIR)/common/utils.c
HEADERS    = $(wildcard include/*.h)

# Executáveis
SEQ_BIN     = $(BIN_DIR)/gauss_jacobi_seq
MPI_OMP_BIN = $(BIN_DIR)/gauss_jacobi_mpi_omp
OMP_GPU_BIN = $(BIN_DIR)/gauss_jacobi_omp_gpu
CUDA_BIN    = $(BIN_DIR)/gauss_jacobi_cuda

.PHONY: all seq mpi_omp omp_gpu cuda dirs clean

all: seq mpi_omp omp_gpu cuda

dirs:
	@mkdir -p $(BIN_DIR) output errors results

seq: $(SEQ_BIN)
$(SEQ_BIN): $(SRC_DIR)/seq/main_seq.c $(COMMON_SRC) $(HEADERS) | dirs
	$(CC) $(CFLAGS) $(SRC_DIR)/seq/main_seq.c $(COMMON_SRC) -o $@ $(LDFLAGS)

mpi_omp: $(MPI_OMP_BIN)
$(MPI_OMP_BIN): $(SRC_DIR)/mpi_omp/main_mpi_omp.c $(COMMON_SRC) $(HEADERS) | dirs
	$(MPICC) $(MPI_FLAGS) $(SRC_DIR)/mpi_omp/main_mpi_omp.c $(COMMON_SRC) -o $@ $(LDFLAGS)

omp_gpu: $(OMP_GPU_BIN)
$(OMP_GPU_BIN): $(SRC_DIR)/omp_gpu/main_omp_gpu.c $(COMMON_SRC) $(HEADERS) | dirs
	$(OMP_GPU_CC) $(OMP_GPU_FLAGS) $(SRC_DIR)/omp_gpu/main_omp_gpu.c $(COMMON_SRC) -o $@ $(LDFLAGS)

cuda: $(CUDA_BIN)
$(CUDA_BIN): $(SRC_DIR)/cuda/main_cuda.cu $(COMMON_SRC) $(HEADERS) | dirs
	$(NVCC) $(CUDA_FLAGS) $(SRC_DIR)/cuda/main_cuda.cu $(COMMON_SRC) -o $@ $(LDFLAGS)

clean:
	rm -rf $(BIN_DIR)