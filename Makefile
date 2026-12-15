# Compiladores
CC      = gcc
MPICC   ?= mpicc
NVCC    ?= nvcc
OMP_GPU_CC ?= nvc

CFLAGS  ?= -O2 -Wall -Wextra
LDFLAGS ?= -lm
GPU_ARCH ?= 80
MPI_CFLAGS ?= -fopenmp
comma := ,
# O nó de login pode não ter driver. Selecione o toolkit carregado em vez do padrão do NVC.
NVHPC_CUDA_VERSION ?= $(shell $(NVCC) --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\),.*/\1/p')
OMP_GPU_CFLAGS ?= -O2 -mp=gpu -gpu=cc$(GPU_ARCH)$(if $(NVHPC_CUDA_VERSION),$(comma)cuda$(NVHPC_CUDA_VERSION))
CUDA_CFLAGS ?= -O2 -arch=sm_$(GPU_ARCH)
INCLUDES = -Iinclude

# Diretórios do projeto
BIN_DIR = bin
SRC_DIR = src

# Fontes comuns
COMMON_SRC = $(addprefix $(SRC_DIR)/common/,benchmark.c csr_matrix.c utils.c env.c rhs.c)
PROGRAM_SRC = $(SRC_DIR)/main.c $(COMMON_SRC)
HEADERS = $(wildcard include/*.h)

METHOD_DIR = $(SRC_DIR)/methods
SEQ_BIN = $(BIN_DIR)/gauss_jacobi_seq
MPI_BIN = $(BIN_DIR)/gauss_jacobi_mpi_omp
OMP_GPU_BIN = $(BIN_DIR)/gauss_jacobi_omp_gpu
CUDA_BIN = $(BIN_DIR)/gauss_jacobi_cuda
CUDA_HOST_OBJ = $(patsubst $(SRC_DIR)/%.c,$(BIN_DIR)/cuda-host/%.o,$(PROGRAM_SRC))
MATRICES = $(addprefix data/,bcsstk21.mtx memplus.mtx add20.mtx thermal2.mtx)
RHS_VECTORS = $(patsubst data/%,data/bs/%,$(MATRICES))

.PHONY: all variants mpi_omp omp_gpu cuda data dirs clean

all: $(SEQ_BIN)

variants: $(SEQ_BIN) $(MPI_BIN) $(OMP_GPU_BIN) $(CUDA_BIN)

mpi_omp: $(MPI_BIN)

omp_gpu: $(OMP_GPU_BIN)

cuda: $(CUDA_BIN)

data: $(MATRICES) $(RHS_VECTORS)

data/%.mtx: data/%.mtx.gz
	@tmp=$$(mktemp "$@.XXXXXX") && \
	trap 'rm -f "$$tmp"' EXIT && \
	gzip -dc "$<" > "$$tmp" && mv "$$tmp" "$@"

dirs:
	@mkdir -p "$(BIN_DIR)" output errors results

$(SEQ_BIN): $(PROGRAM_SRC) $(METHOD_DIR)/gauss_jacobi_seq.c $(HEADERS) | dirs
	$(CC) $(CPPFLAGS) $(INCLUDES) $(CFLAGS) $(filter %.c,$^) -o "$@" $(LDFLAGS)

$(MPI_BIN): $(COMMON_SRC) $(METHOD_DIR)/gauss_jacobi_mpi_omp.c $(HEADERS) | dirs
	$(MPICC) $(CPPFLAGS) $(INCLUDES) $(CFLAGS) $(MPI_CFLAGS) $(filter %.c,$^) -o "$@" $(LDFLAGS)

$(OMP_GPU_BIN): $(PROGRAM_SRC) $(METHOD_DIR)/gauss_jacobi_omp_gpu.c $(HEADERS) | dirs
	$(OMP_GPU_CC) $(CPPFLAGS) $(INCLUDES) $(OMP_GPU_CFLAGS) -DJACOBI_METHOD=2 $(filter %.c,$^) -o "$@" $(LDFLAGS)

$(BIN_DIR)/cuda-host/%.o: $(SRC_DIR)/%.c $(HEADERS) | dirs
	@mkdir -p "$(@D)"
	$(CC) $(CPPFLAGS) $(INCLUDES) $(CFLAGS) -DJACOBI_METHOD=3 -c "$<" -o "$@"

$(CUDA_BIN): $(METHOD_DIR)/gauss_jacobi_cuda.cu $(CUDA_HOST_OBJ) $(HEADERS) | dirs
	$(NVCC) $(INCLUDES) $(CUDA_CFLAGS) $(filter %.cu %.o,$^) -o "$@" $(LDFLAGS)

clean:
	rm -rf "$(BIN_DIR)"
