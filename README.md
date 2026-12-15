# Paralelização do método de Gauss-Jacobi (BSP - HPC)

O projeto implementa e compara quatro versões de **Gauss-Jacobi** para sistemas lineares esparsos ($Ax = b$). As versões sequencial, MPI + OpenMP, OpenMP em GPU e CUDA usam matrizes em **CSR (*Compressed Sparse Row*)** e seguem o modelo **BSP (*Bulk Synchronous Parallel*)**.

Projeto desenvolvido para a disciplina de **Computação de Alto Desempenho (CAD)** com execução e avaliação experimental no supercomputador do **NPAD/UFRN**.

Esta branch reúne a versão de **João Lucas (JJoaoll)** para a entrega do projeto em grupo.

---

## Sumário

- [Relatório e resultados](#relatório-e-resultados)
- [Visão geral do problema](#visão-geral-do-problema)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Conjunto de dados (suíte de matrizes)](#conjunto-de-dados-suíte-de-matrizes)
- [Compilação](#compilação)
- [Execução local](#execução-local)
- [Execução no NPAD (SLURM)](#execução-no-npad-slurm)

---

## Relatório e resultados

A campanha no NPAD registrou **153 execuções válidas em 51 configurações**, com três repetições por configuração. O relatório apresenta os tempos dos solvers, as curvas de escalabilidade e a validação numérica.

- [Relatório final em PDF](relatorio/Relatorio_Gauss_Jacobi_NPAD.pdf)
- [15 gráficos em PNG](relatorio/figuras) e [pacote ZIP dos gráficos](relatorio/Graficos_Gauss_Jacobi_NPAD.zip)
- [Dados da campanha em ZIP](dados%20dos%20resultados.zip) com o manifesto, os resultados por execução, as tabelas consolidadas e os logs. As tabelas estão em `results/npad/run.edxnudqh/` dentro do pacote.
- [Resultados da campanha sequencial anterior](resultados_seq.csv)
- [Enunciado do projeto](Projeto_Final.pptx-1.pdf)

## Visão Geral do Problema

O método de **Gauss-Jacobi** calcula a aproximação de cada incógnita $x_i^{(k+1)}$ exclusivamente a partir dos valores da iteração imediatamente anterior $x^{(k)}$:

$$x_i^{(k+1)} = \frac{1}{A_{ii}} \left( b_i - \sum_{j \neq i} A_{ij} x_j^{(k)} \right)$$

Essa formulação confere **elevado paralelismo intrínseco**, pois o cálculo de cada linha é independente durante o superpasso de computação, sem condições de corrida.

### Características da implementação

* **Formato CSR (*Compressed Sparse Row*).** Os vetores `values`, `col_idx` e `row_ptr` representam as entradas da matriz, e `diag` guarda a diagonal principal.

* **Vetor de termos independentes.** Cada matriz tem um vetor $b$ sorteado uma vez e salvo em `data/bs/`. O programa lê esse vetor no início de cada execução e usa $x^{(0)}=0$.

* **Critério de parada.** As quatro versões usam a variação escalada $\|x^{(k+1)} - x^{(k)}\|_\infty / \max(1, \|x^{(k+1)}\|_\infty)$. Por padrão, o solver para abaixo de $10^{-12}$ ou ao alcançar 1 bilhão de iterações. Uma variação infinita ou indefinida encerra a execução com o status `FALHA NUMÉRICA`.

* **Validação numérica.** O relatório registra a variação entre iterações e calcula o resíduo final $\|Ax-b\|_\infty$ depois do solver.

---

## Estrutura do Projeto

```text
projeto-hpc-bsp/
├── Makefile
├── README.md
├── .gitignore
├── data/
│   ├── bcsstk21.mtx.gz
│   ├── memplus.mtx.gz
│   ├── add20.mtx.gz
│   ├── thermal2.mtx.gz
│   └── bs/
│       ├── bcsstk21.mtx
│       ├── memplus.mtx
│       ├── add20.mtx
│       └── thermal2.mtx
├── include/
│   ├── benchmark.h
│   ├── csr_matrix.h
│   ├── env.h
│   ├── methods.h
│   ├── rhs.h
│   └── utils.h
├── src/
│   ├── main.c
│   ├── common/
│   │   ├── benchmark.c
│   │   ├── csr_matrix.c
│   │   ├── env.c
│   │   ├── rhs.c
│   │   └── utils.c
│   ├── methods/
│   │   ├── gauss_jacobi_seq.c
│   │   ├── gauss_jacobi_mpi_omp.c
│   │   ├── gauss_jacobi_omp_gpu.c
│   │   └── gauss_jacobi_cuda.cu
├── bin/
├── scripts/
│   ├── job_seq.sh
│   ├── job_seq_suite.sh
│   ├── submit_seq_suite.sh
│   ├── job_npad.sh
│   └── npad_suite.py
├── relatorio/
│   ├── Relatorio_Gauss_Jacobi_NPAD.pdf
│   ├── Graficos_Gauss_Jacobi_NPAD.zip
│   └── figuras/
├── output/
├── errors/
└── results/
```

---

## Conjunto de Dados (Suíte de Matrizes)

As matrizes utilizadas no projeto provêm dos repositórios *NIST Matrix Market* e *SuiteSparse*:

| ID (`MATRIX`) | Matriz | Dimensão ($N$) | Entradas no CSR | Densidade no CSR | Aplicação |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 0 | `bcsstk21.mtx` | 3.600 | 26.600 | 0,205% | Rigidez estrutural (validação rápida) |
| 1 | `memplus.mtx` | 17.758 | 126.150 | 0,040% | Simulação de circuito de memória |
| 2 | `add20.mtx` | 2.395 | 17.319 | 0,302% | Circuito somador de 20 bits |
| 3 | `thermal2.mtx` | 1.228.045 | 8.580.313 | 0,0005% | Problema térmico não-estruturado em grande escala |

### Preparação das matrizes e vetores

Os arquivos compactados das quatro matrizes ficam em `data/`. Execute `make data` para gerar as matrizes `.mtx`. Os vetores já estão salvos em `data/bs/` com os mesmos nomes das matrizes. Por exemplo, `MATRIX=2` usa `data/add20.mtx` com `data/bs/add20.mtx`.

Cada vetor foi sorteado uniformemente entre os inteiros de `-100` a `100`, inclusive, com `random.Random(42)` em Python na ordem dos IDs da tabela. O formato é Matrix Market `array integer general`, com dimensão `N 1` e um inteiro por linha. A compilação e as execuções reutilizam os arquivos salvos.

O CSR inclui as entradas explicitamente armazenadas, inclusive zeros.

- NIST Matrix Market — [bcsstk21](https://math.nist.gov/MatrixMarket/data/Harwell-Boeing/bcsstruc3/bcsstk21.html), [memplus](https://math.nist.gov/MatrixMarket/data/misc/hamm/memplus.html) e [add20](https://math.nist.gov/MatrixMarket/data/misc/hamm/add20.html).
- SuiteSparse Matrix Collection — [thermal2](https://sparse.tamu.edu/Schmid/thermal2).

---

## Compilação

Para compilar o sequencial e preparar os dados, use GCC, GNU Make e gzip.

```bash
# Compilar o sequencial e preparar os dados
make all data

# Compilar as quatro versões
make variants data

# Limpar executáveis gerados
make clean
```

Os alvos `mpi_omp`, `omp_gpu` e `cuda` compilam cada versão avulsa. Por padrão, eles usam
`mpicc` com suporte a OpenMP, `nvc` com offload e `nvcc`, respectivamente. Use os módulos
que disponibilizam esses compiladores no ambiente de submissão do NPAD. Os compiladores
e flags podem ser configurados por `MPICC`, `NVCC`, `OMP_GPU_CC`, `MPI_CFLAGS`,
`CUDA_CFLAGS` e `OMP_GPU_CFLAGS`. O alvo `variants` usa `GPU_ARCH=80` por padrão.

---

## Execução local

Na raiz do projeto, prepare os dados e rode o sequencial com o ID da matriz da tabela.

```bash
make all data
METHOD=0 MATRIX=0 ./bin/gauss_jacobi_seq
```

Use o `METHOD` correspondente ao executável que foi compilado.

| `METHOD` | Versão | Executável em `bin/` | CSV padrão em `results/` |
| :---: | :--- | :--- | :--- |
| 0 | Sequencial | `gauss_jacobi_seq` | `results_seq_b.csv` |
| 1 | MPI + OpenMP | `gauss_jacobi_mpi_omp` | `results_mpi_omp.csv` |
| 2 | OpenMP em GPU | `gauss_jacobi_omp_gpu` | `results_omp_gpu.csv` |
| 3 | CUDA | `gauss_jacobi_cuda` | `results_cuda.csv` |

```bash
METHOD=1 MATRIX=0 OMP_NUM_THREADS=2 mpirun -np 2 ./bin/gauss_jacobi_mpi_omp
METHOD=2 MATRIX=0 ./bin/gauss_jacobi_omp_gpu
METHOD=3 MATRIX=0 ./bin/gauss_jacobi_cuda
```

Cada chamada roda o solver uma vez. Para usar entradas próprias no formato Matrix Market, informe juntos `MATRIX_PATH` e `RHS_PATH` no lugar de `MATRIX`. Defina `FIXED_ITERATIONS` com um inteiro positivo para executar uma quantidade fixa de passos e use `RESULT_CSV` para escolher outro arquivo de saída.

O CSV registra as iterações, o status de parada, a variação absoluta e escalada e o resíduo $\|Ax-b\|_\infty$. O tempo total soma a leitura e montagem de $A$, a leitura de $b$ e o tempo do solver.

## Execução no NPAD (SLURM)

A campanha compila e submete as quatro versões. Execute na raiz do projeto no nó de login do NPAD,
com Python 3.8 ou superior e os compiladores descritos acima disponíveis.

```bash
python3 scripts/npad_suite.py submit
```

O comando imprime o diretório da campanha e os IDs do Slurm. O padrão usa `amd-512` para CPU e
`gpu-4-a100` para GPU. A comunicação MPI nos jobs usa `srun --mpi=pmix`. Caso o módulo MPI
ou a sua conta exijam outra configuração, ajuste `--slurm-mpi`, `--cpu-partition`,
`--gpu-partition` ou `--account`. A opção `--gpu-arch` permite informar a arquitetura
quando a partição for alterada. As partições publicadas pelo NPAD constam na
[documentação de hardware](https://npad.ufrn.br/npad/hardware).

- **Escala forte e comparação CPU/GPU.** As quatro matrizes rodam com o mesmo critério em todas
  as versões. `bcsstk21`, `memplus` e `add20` rodam por tolerância. `thermal2`
  usa 1.000 passos fixos por padrão. O híbrido roda em sete configurações de processos,
  threads e nós. CUDA, OpenMP GPU e o sequencial de referência da GPU compartilham a mesma alocação.
- **Escala fraca.** O híbrido usa grades 2D com uma diagonal dominante e a solução conhecida
  $x=\boldsymbol{1}$. As grades têm 16.384 linhas por núcleo, e cada execução usa a mesma
  quantidade de passos.
- **Repetições.** Cada configuração roda três vezes. `--repetitions 10` altera a quantidade
  de repetições e `--iterations` altera os passos de `thermal2` e da escala fraca.

```bash
# Exibir o plano ou submeter uma amostra curta das quatro versões
python3 scripts/npad_suite.py submit --dry-run
python3 scripts/npad_suite.py submit --smoke
```

O Slurm inicia a coleta quando os arrays da campanha terminam. Em `results/npad/run.XXXXXX/`,
`resultados.csv` registra cada execução prevista, `resumo.csv` traz tempos, speedups e
eficiência, e `pendencias.csv` identifica casos sem um resultado utilizável. Os arquivos
`manifesto.json`, `jobs.csv`, `logs/` e `raw/` associam cada medição aos parâmetros e ao job.

Os speedups usam a mediana do solver. O híbrido usa o sequencial da partição de CPU para
`speedup_vs_seq` e o híbrido `1×1` para as curvas de escala forte e fraca. As versões GPU usam
o sequencial da partição GPU, e `speedup_cuda_vs_omp_gpu` compara diretamente as duas versões.
Na CPU, o CSV registra os máximos dos tempos por processo e o desequilíbrio de cálculo
como máximo dividido pela média. O tempo das coletivas inclui a espera entre processos.
Na GPU, os tempos de envio e retorno medem a entrada de dados e a saída da solução.
O tempo de computação inclui o laço, as reduções e a sincronização dos escalares de parada.

Se precisar consolidar novamente, use o caminho impresso na submissão.

```bash
python3 scripts/npad_suite.py collect results/npad/run.XXXXXX
```

### Jobs sequenciais avulsos

* **Versão Sequencial (Baseline):**
  ```bash
  make all data
  sbatch --export=ALL,METHOD=0,MATRIX=0 scripts/job_seq.sh
  ```

* **Campanha sequencial no `amd-3tb`:**
  ```bash
  bash scripts/submit_seq_suite.sh
  ```
  O script prepara os dados, compila uma vez e submete um array de 40 tarefas ao Slurm. Cada matriz roda 10 vezes, com até quatro tarefas simultâneas. Cada tarefa usa um núcleo, solicita 2 GB de RAM e tem limite de seis horas. A fila continua depois de sair do SSH, e a campanha inteira pode atravessar vários dias. O Slurm pode reenfileirar uma tarefa após uma falha de nó. Nesse caso, a execução reinicia do começo se ainda não houver um CSV completo.

  O comando imprime o ID do array e o diretório em `results/seq-suite/`. Ele copia os vetores $b$ para esse diretório na submissão, e as dez repetições de cada matriz usam a mesma cópia. Os logs ficam nesse diretório em `slurm-<ID>_<tarefa>.out` e `.err`. Cada repetição concluída grava seu próprio `matrix-<MATRIX>/rep-<1 a 10>/results_seq.csv`.

  Use `sacct -X -j ID_DO_ARRAY --format=JobID,State,Elapsed,Timelimit,NodeList` para conferir o estado de cada tarefa. Se uma tarefa exceder o tempo, você pode submeter só o índice dela no mesmo diretório. Por exemplo, para reenviar a tarefa `17` com 12 horas, se a partição e sua conta permitirem:

  ```bash
  run_dir="$PWD/results/seq-suite/run.XXXXXX"  # Use o diretório impresso na submissão.
  sbatch --chdir="$run_dir" --array=17 --time=12:00:00 "$run_dir/job_seq_suite.sh"
  ```

---

### Monitoramento da fila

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
