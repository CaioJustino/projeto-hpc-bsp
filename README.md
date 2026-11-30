# Paralelização do Método de Gauss-Jacobi (BSP - HPC)

O presente projeto designa a implementação modular e análise de desempenho do método iterativo de **Gauss-Jacobi** para sistemas lineares esparsos de grande porte ($Ax = b$), utilizando o modelo de computação paralela **BSP (*Bulk Synchronous Parallel*)** no formato **CSR (*Compressed Sparse Row*)**.

Projeto desenvolvido para a disciplina de **Computação de Alto Desempenho (CAD)** com execução e avaliação experimental no supercomputador do **NPAD/UFRN**.

* **Preparação das matrizes:** execute `make data` na raiz do projeto.

---

## Sumário

- [Visão Geral do Problema](#visão-geral-do-problema)
- [Estrutura do Projeto](#estrutura-do-projeto)
- [Conjunto de Dados (Suíte de Matrizes)](#conjunto-de-dados-suíte-de-matrizes)
- [Compilação](#compilação)
- [Execução no NPAD (SLURM)](#execução-no-npad-slurm)

---

## Visão Geral do Problema

O método de **Gauss-Jacobi** calcula a aproximação de cada incógnita $x_i^{(k+1)}$ exclusivamente a partir dos valores da iteração imediatamente anterior $x^{(k)}$:

$$x_i^{(k+1)} = \frac{1}{A_{ii}} \left( b_i - \sum_{j \neq i} A_{ij} x_j^{(k)} \right)$$

Essa formulação confere **elevado paralelismo intrínseco**, pois o cálculo de cada linha é independente durante o superpasso de computação, sem condições de corrida.

### Características da Implementação:

* **Formato CSR (*Compressed Sparse Row*):** Armazena apenas os valores não-nulos (`values`, `col_idx`, `row_ptr`) e um vetor direto da diagonal principal (`diag`), reduzindo drasticamente o uso de memória em relação a matrizes densas.

* **Validação Analítica Exata ($x^* = [1, 1, \dots, 1]^T$):** O vetor independente $b$ é gerado pela soma das linhas de $A$ ($b_i = \sum_j A_{ij}$), permitindo calcular em tempo real o erro analítico real $\|x - 1\|_\infty$ e verificar a corretude numérica de cada versão.

* **Critério de parada.** O sequencial para quando a variação máxima $\|x^{(k+1)} - x^{(k)}\|_\infty$ fica abaixo de $10^{-12}$ ou quando alcança 1 bilhão de iterações. Uma variação infinita ou indefinida encerra a execução com o status `FALHA NUMÉRICA`.

---

## Estrutura do Projeto

```text
projeto-hpc-bsp/
├── Makefile
├── README.md
├── .gitignore
├── data/
│   ├── bcsstk21.mtx
│   ├── memplus.mtx
│   ├── s3dkq4m2.mtx
│   └── thermal2.mtx
├── include/
│   ├── csr_matrix.h
│   ├── env.h
│   ├── methods.h
│   └── utils.h
├── src/
│   ├── main.c
│   ├── common/
│   │   ├── csr_matrix.c
│   │   ├── env.c
│   │   └── utils.c
│   ├── methods/
│   │   └── gauss_jacobi_seq.c
│   ├── mpi_omp/
│   ├── omp_gpu/
│   └── cuda/
├── bin/
├── scripts/
│   ├── job_seq.sh
│   ├── job_mpi_omp.sh
│   ├── job_omp_gpu.sh
│   └── job_cuda.sh
├── output/
├── errors/
└── results/
```

---

## Conjunto de Dados (Suíte de Matrizes)

As matrizes utilizadas no projeto provêm dos repositórios *NIST Matrix Market* e *SuiteSparse*:

| ID (`MATRIX`) | Matriz | Dimensão ($N$) | Elementos Não-Nulos ($NNZ$) | Densidade | Aplicação |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 0 | `bcsstk21.mtx` | 3.600 | 26.600 | 0,205% | Rigidez estrutural (validação rápida) |
| 1 | `memplus.mtx` | 17.758 | 126.150 | 0,040% | Simulação de circuito de memória |
| 2 | `s3dkq4m2.mtx` | 90.449 | 4.427.725 | 0,054% | Análise de elementos finitos (cilindro) |
| 3 | `thermal2.mtx` | 1.228.045 | 8.580.313 | 0,0005% | Problema térmico não-estruturado em grande escala |

### Preparação das matrizes

Os quatro arquivos compactados estão em `data/`. Execute `make data` para gerar os `.mtx` usados pelo programa.

- NIST Matrix Market — [bcsstk21](https://math.nist.gov/MatrixMarket/data/Harwell-Boeing/bcsstruc3/bcsstk21.html), [memplus](https://math.nist.gov/MatrixMarket/data/misc/hamm/memplus.html) e [s3dkq4m2](https://math.nist.gov/MatrixMarket/data/misc/cylshell/s3dkq4m2.html).
- SuiteSparse Matrix Collection — [thermal2](https://sparse.tamu.edu/Schmid/thermal2).

---

## Compilação

O projeto conta com compilação centralizada via `Makefile`.

```bash
# Compilar o executável
make

# Limpar executáveis gerados
make clean
```

---

## Execução sequencial pelo ambiente

Na raiz do projeto, use `METHOD=0` para selecionar o sequencial e `MATRIX` para informar o ID da tabela.

```bash
METHOD=0 MATRIX=0 ./bin/gauss_jacobi_seq
```

Cada chamada recebe apenas `METHOD` e `MATRIX` pelo ambiente e roda o solver uma vez. O relatório e o CSV registram a quantidade de iterações e o status de parada.

## Execução no NPAD (SLURM)

A execução dos experimentos no supercomputador é gerenciada pelo **SLURM**. Execute `make data` uma vez na raiz do projeto antes de submeter os jobs. Cada versão possui seu respectivo script de submissão dentro do diretório `scripts/`, configurado com a partição e os recursos adequados para seu hardware-alvo (CPU ou nós com aceleradores GPU).

### 1. Submissão dos Jobs

* **Versão Sequencial (Baseline):**
  ```bash
  sbatch --export=ALL,METHOD=0,MATRIX=0 scripts/job_seq.sh
  ```

* **Campanha sequencial no `amd-3tb`:**
  ```bash
  bash scripts/submit_seq_suite.sh
  ```
  O script prepara os dados, compila uma vez e submete um array de 40 tarefas ao Slurm. Cada matriz roda 10 vezes, com até quatro tarefas simultâneas. Cada tarefa usa um núcleo, solicita 2 GB de RAM e tem limite de seis horas. A fila continua depois de sair do SSH, e a campanha inteira pode atravessar vários dias. O Slurm pode reenfileirar uma tarefa após uma falha de nó. Nesse caso, a execução reinicia do começo se ainda não houver um CSV completo.

  O comando imprime o ID do array e o diretório em `results/seq-suite/`. Os logs ficam nesse diretório em `slurm-<ID>_<tarefa>.out` e `.err`. Cada repetição concluída grava seu próprio `matrix-<MATRIX>/rep-<1 a 10>/results_seq.csv`.

  Use `sacct -X -j ID_DO_ARRAY --format=JobID,State,Elapsed,Timelimit,NodeList` para conferir o estado de cada tarefa. Se uma tarefa exceder o tempo, você pode submeter só o índice dela no mesmo diretório. Por exemplo, para reenviar a tarefa `17` com 12 horas, se a partição e sua conta permitirem:

  ```bash
  run_dir="$PWD/results/seq-suite/run.XXXXXX"  # Use o diretório impresso na submissão.
  sbatch --chdir="$run_dir" --array=17 --time=12:00:00 "$run_dir/job_seq_suite.sh"
  ```

* **Versão Híbrida (MPI + OpenMP):**
  ```bash
  sbatch scripts/job_mpi_omp.sh
  ```

* **Versão OpenMP Offloading (GPU):**
  ```bash
  sbatch scripts/job_omp_gpu.sh
  ```

* **Versão CUDA Nativo (GPU):**
  ```bash
  sbatch scripts/job_cuda.sh
  ```

---

### 2. Gerenciamento e Monitoramento da Fila

```bash
# Verificar status dos jobs em execução na fila
squeue -u $USER

# Cancelar um job em execução
scancel <JOB_ID>

# Acompanhar a saída de um job em tempo real
tail -f output/<JOB_ID>.out
```

---

**Discentes:** Caio Justino, João Lucas e Liriel Felix.
