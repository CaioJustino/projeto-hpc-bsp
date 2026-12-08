# Paralelização do Método de Gauss-Jacobi (BSP - HPC)

Implementação modular e análise de desempenho do método iterativo de **Gauss-Jacobi** para sistemas lineares esparsos de grande porte ($Ax = b$), utilizando o modelo **BSP (*Bulk Synchronous Parallel*)** e armazenamento **CSR (*Compressed Sparse Row*)**.

Projeto desenvolvido para a disciplina de **Computação de Alto Desempenho (IMD1116)** com execução experimental no supercomputador do **NPAD/UFRN**.

* **Discentes:** Caio Justino, João Lucas e Liriel Felix.

---

## Sumário

- [Visão Geral do Problema](#visão-geral-do-problema)
- [Arquitetura e Organização do Projeto](#arquitetura-e-organização-do-projeto)
- [Conjunto de Dados (Suíte de Matrizes)](#conjunto-de-dados-suíte-de-matrizes)
- [Compilação](#compilação)
- [Execução no NPAD (SLURM)](#execução-no-npad-slurm)

---

## Visão Geral do Problema

O método de **Gauss-Jacobi** calcula a aproximação de cada incógnita $x_i^{(k+1)}$ usando exclusivamente os valores da iteração imediatamente anterior $x^{(k)}$:

$$x_i^{(k+1)} = \frac{1}{A_{ii}} \left( b_i - \sum_{j \neq i} A_{ij} x_j^{(k)} \right)$$

Por não haver dependência intra-iteração entre as linhas, o algoritmo possui **elevado paralelismo intrínseco** e se encaixa diretamente no modelo **BSP**: computação local independente seguida de sincronização global ao final de cada iteração.

### Padrão Compartilhado pelas 4 Versões
* **Formato CSR:** Armazena apenas os elementos não-nulos (`row_ptr`, `col_idx`, `values`) e um vetor auxiliar da diagonal principal (`diag`).
* **Vetor $b$ determinístico:** Todas as versões inicializam $x^{(0)} = 0$ e geram em memória o mesmo vetor $b$ inteiro (semente fixa `42` no intervalo $[-100, 100]$), sem arquivos auxiliares externos.
* **Critério de parada:** Variação escalada $\|x^{(k+1)} - x^{(k)}\|_\infty / \max(1, \|x^{(k+1)}\|_\infty) < 10^{-12}$ (`TOL`) ou limite de iterações (`MAX_ITER`).
* **Métricas coletadas:** Tempo de I/O (leitura e montagem CSR), tempo de comunicação MPI (`MPI+OpenMP`), tempo de transferência CPU $\leftrightarrow$ GPU (`OpenMP GPU` e `CUDA`), tempo do solver, MFlops/s e resíduo real $\|Ax - b\|_\infty$, salvos em CSV na pasta `results/`.

---

## Arquitetura e Organização do Projeto

A estrutura separa o código comum (`include/` e `src/common/`) das quatro implementações independentes, facilitando a manutenção e a comparação justa de desempenho:

```text
projeto-hpc-bsp/
├── Makefile                     # Compilação centralizada (seq, mpi_omp, omp_gpu, cuda)
├── README.md                    # Documentação do projeto
├── .gitignore
├── resultados_seq.csv           # Resultados consolidados da campanha sequencial
├── data/                        # Apenas as 4 matrizes esparsas no formato .mtx
│   ├── bcsstk21.mtx
│   ├── memplus.mtx
│   ├── add20.mtx
│   └── thermal2.mtx
├── include/                     # Cabeçalhos compartilhados (compatíveis com C e CUDA)
│   ├── csr_matrix.h             # Estrutura CSRMatrix, leitura .mtx, init de b e resíduo
│   └── utils.h                  # Timer, seleção de matriz (MATRIX=0..3), relatório e CSV
├── src/
│   ├── common/                  # Código reutilizado por todas as versões
│   │   ├── csr_matrix.c
│   │   └── utils.c
│   ├── seq/
│   │   └── main_seq.c           # Versão 1: Baseline Sequencial (CPU)
│   ├── mpi_omp/
│   │   └── main_mpi_omp.c       # Versão 2: Híbrida MPI + OpenMP (CPU distribuída/compartilhada)
│   ├── omp_gpu/
│   │   └── main_omp_gpu.c       # Versão 3: OpenMP Target Offloading (GPU)
│   └── cuda/
│       └── main_cuda.cu         # Versão 4: CUDA Nativo (GPU)
├── bin/                         # Executáveis gerados (gauss_jacobi_*)
├── scripts/                     # Um script SLURM independente para cada versão
│   ├── job_seq.sh
│   ├── job_mpi_omp.sh
│   ├── job_omp_gpu.sh
│   └── job_cuda.sh
├── results/                     # Arquivos CSV gerados por cada paradigma
├── output/                      # Logs padrão do SLURM (%j.out)
└── errors/                      # Logs de erro do SLURM (%j.err)
```

---

## Conjunto de Dados (Suíte de Matrizes)

| ID (`MATRIX`) | Matriz | Dimensão ($N$) | Entradas no CSR | Densidade | Aplicação |
| :---: | :--- | :---: | :---: | :---: | :--- |
| `0` | `bcsstk21.mtx` | 3.600 | 26.600 | 0,205% | Rigidez estrutural |
| `1` | `memplus.mtx` | 17.758 | 126.150 | 0,040% | Simulação de circuito de memória |
| `2` | `add20.mtx` | 2.395 | 17.319 | 0,302% | Circuito somador de 20 bits |
| `3` | `thermal2.mtx` | 1.228.045 | 8.580.313 | 0,0005% | Problema térmico em grande escala |

As quatro matrizes `.mtx` ficam diretamente dentro da pasta `data/`.

---

## Compilação

```bash
# Compilar versões individualmente
make seq
make mpi_omp
make omp_gpu
make cuda

# Compilar todas as versões
make all

# Limpar executáveis gerados
make clean
```

> **Nota:** Para executar diretamente um binário específico fora dos scripts, informe a matriz desejada (`0` a `3`) via variável `MATRIX` ou argumento (ex.: `MATRIX=0 ./bin/gauss_jacobi_seq`), podendo opcionalmente limitar iterações com `MAX_ITER` (ex.: `MATRIX=3 MAX_ITER=5000 ./bin/gauss_jacobi_cuda`).

---

## Execução no NPAD (SLURM)

Cada paradigma possui seu próprio script de submissão em `scripts/`. Submeta a partir da raiz do projeto:

```bash
# 1. Versão Sequencial (partição amd-512)
sbatch scripts/job_seq.sh

# 2. Versão Híbrida MPI + OpenMP (2 nós na partição amd-512, variando processos MPI e threads OpenMP)
sbatch scripts/job_mpi_omp.sh

# 3. Versão OpenMP Offloading em GPU (partição gpu-4-a100, 1 GPU)
sbatch scripts/job_omp_gpu.sh

# 4. Versão CUDA Nativo (partição gpu-4-a100, 1 GPU)
sbatch scripts/job_cuda.sh
```

> Caso queira submeter apenas uma matriz específica em qualquer script, utilize `--export`:
> `sbatch --export=ALL,MATRIX=0 scripts/job_cuda.sh`

### Monitoramento e Resultados

```bash
# Acompanhar jobs na fila
squeue -u $USER

# Cancelar um job
scancel <JOB_ID>

# Acompanhar a saída em tempo real
tail -f output/<JOB_ID>.out
```

Os arquivos CSV consolidados de cada versão ficam salvos em `results/` (`results_seq.csv`, `results_mpi_omp.csv`, `results_omp_gpu.csv` e `results_cuda.csv`).

---

## Geração de Gráficos e Tabela Comparativa

Após coletar os CSVs em `results/`, execute o script [plot.py](file:///home/caio/Documents/Estudos/Trabalhos/CAD/Unidade%20III/projeto-hpc-bsp/plot.py) (requer `matplotlib` e `numpy`) na raiz do projeto:

```bash
python3 plot.py
# ou usando uv:
uv run --with matplotlib --with numpy python plot.py
```

O script gera `results/resumo_comparativo.csv` e 6 gráficos em `results/plots/`:
* `01_tempo_execucao_comparativo.png` — Tempo do solver e throughput (`MFlops/s`) entre os 4 paradigmas;
* `02_speedup_paradigmas.png` — Speedup global sobre o baseline sequencial;
* `03_escalabilidade_forte_mpi_omp.png` — Escalabilidade forte e eficiência paralela no `MPI+OpenMP`;
* `04_escalabilidade_fraca.png` — Escalabilidade fraca e sensibilidade ao tamanho da matriz;
* `05_overhead_comunicacao_mpi.png` — Decomposição computação vs. comunicação MPI;
* `06_gpu_omp_vs_cuda_transferencia.png` — OpenMP-GPU vs. CUDA e peso da transferência CPU $\leftrightarrow$ GPU.