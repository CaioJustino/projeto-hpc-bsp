# Gauss–Jacobi para matrizes esparsas

Implementação e avaliação de quatro versões de **Gauss–Jacobi** para resolver sistemas lineares esparsos ($Ax=b$) em **CSR** (*Compressed Sparse Row*). O projeto compara o sequencial, MPI + OpenMP na CPU, OpenMP em GPU e CUDA usando o modelo **BSP** (*Bulk Synchronous Parallel*).

Trabalho da disciplina de Computação de Alto Desempenho da UFRN, com medições no NPAD. Esta branch é a versão de **João Lucas (JJoaoll)** para a entrega do projeto em grupo.

## Início rápido

Com GCC, GNU Make e gzip disponíveis, rode um teste de oito iterações na matriz `add20` a partir da raiz do repositório.

```bash
make all data/add20.mtx
METHOD=0 MATRIX=2 FIXED_ITERATIONS=8 RESULT_CSV=results/teste_rapido.csv ./bin/gauss_jacobi_seq
```

A execução exibe o status `ITERAÇÕES FIXAS` e grava os tempos e o resíduo em `results/teste_rapido.csv`. Para executar por tolerância, retire `FIXED_ITERATIONS=8`.

[Resultados](#relatório-e-resultados) · [Matrizes](#matrizes) · [Compilação e execução](#compilação-e-execução) · [Campanha no NPAD](#campanha-no-npad) · [Método e código](#método-e-código)

## Relatório e resultados

A campanha no NPAD registrou **153 execuções válidas em 51 configurações**, com três repetições por configuração. Em `thermal2`, o solver OpenMP em GPU atingiu **39,48×** de aceleração sobre o sequencial da mesma partição GPU, pela mediana do tempo de 1.000 iterações. Em `add20`, os dois solvers GPU levaram mais tempo que o sequencial de referência para essa matriz.

![Aceleração de MPI + OpenMP, OpenMP em GPU e CUDA sobre o sequencial para as quatro matrizes, medida no solver e de ponta a ponta](relatorio/figuras/04_speedup_sobre_sequencial.png)

O gráfico usa como referência o sequencial rodando na CPU de cada partição, `amd-512` para MPI + OpenMP e `gpu-4-a100` para os dois solvers em GPU. O tempo de ponta a ponta soma o tempo do solver, a leitura da matriz, a conversão para CSR e a leitura do vetor $b$.

- [Relatório final em PDF](relatorio/Relatorio_Gauss_Jacobi_NPAD.pdf)
- [Gráficos em PNG](relatorio/figuras) e [pacote ZIP com os 15 gráficos](relatorio/Graficos_Gauss_Jacobi_NPAD.zip)
- [Dados da campanha em ZIP](dados%20dos%20resultados.zip)
- [Resultados da campanha sequencial anterior](resultados_seq.csv)
- [Enunciado do projeto](Projeto_Final.pptx-1.pdf)

### Reproduzir as tabelas da campanha arquivada

O ZIP contém o manifesto, as medições por execução e os logs. Com Python 3.8 ou superior, é possível refazer a consolidação a partir dessas medições em qualquer máquina.

```bash
python3 -m zipfile -e 'dados dos resultados.zip' campanha-npad
python3 scripts/npad_suite.py collect campanha-npad/results/npad/run.edxnudqh
```

O comando recria `resultados.csv`, `resumo.csv` e `pendencias.csv` no diretório extraído e informa quantas execuções são válidas.

## Matrizes

Use `MATRIX` para escolher uma das quatro entradas da campanha.

| ID (`MATRIX`) | Matriz | Dimensão ($N$) | Entradas no CSR | Densidade no CSR | Aplicação |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 0 | `bcsstk21.mtx` | 3.600 | 26.600 | 0,205% | Rigidez estrutural |
| 1 | `memplus.mtx` | 17.758 | 126.150 | 0,040% | Simulação de circuito de memória |
| 2 | `add20.mtx` | 2.395 | 17.319 | 0,302% | Circuito somador de 20 bits |
| 3 | `thermal2.mtx` | 1.228.045 | 8.580.313 | 0,00057% | Problema térmico não estruturado |

O alvo `make data` descompacta as quatro matrizes em `data/`. Os vetores $b$ já estão em `data/bs/` com os mesmos nomes. Por exemplo, `MATRIX=2` lê `data/add20.mtx` e `data/bs/add20.mtx`.

Os valores de $b$ foram sorteados uniformemente entre `-100` e `100`, inclusive, com `random.Random(42)` do Python na ordem dos IDs da tabela. Todas as versões reutilizam esses vetores.

O número de entradas no CSR conta os zeros explícitos e, nas matrizes simétricas, o espelhamento das entradas fora da diagonal.

- NIST Matrix Market — [bcsstk21](https://math.nist.gov/MatrixMarket/data/Harwell-Boeing/bcsstruc3/bcsstk21.html), [memplus](https://math.nist.gov/MatrixMarket/data/misc/hamm/memplus.html) e [add20](https://math.nist.gov/MatrixMarket/data/misc/hamm/add20.html).
- SuiteSparse Matrix Collection — [thermal2](https://sparse.tamu.edu/Schmid/thermal2).

## Compilação e execução

```bash
# Sequencial e as quatro matrizes
make all data

# Quatro versões e matrizes, com todos os compiladores disponíveis
make variants data
```

Para compilar uma versão individualmente, use o alvo correspondente. Os CSVs de execuções avulsas ficam em `results/`.

| `METHOD` | Versão | Alvo do Make | Compilador padrão | Executável em `bin/` | CSV padrão |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 0 | Sequencial | `all` | `gcc` | `gauss_jacobi_seq` | `results_seq_b.csv` |
| 1 | MPI + OpenMP | `mpi_omp` | `mpicc` com OpenMP | `gauss_jacobi_mpi_omp` | `results_mpi_omp.csv` |
| 2 | OpenMP em GPU | `omp_gpu` | `nvc` com offload | `gauss_jacobi_omp_gpu` | `results_omp_gpu.csv` |
| 3 | CUDA | `cuda` | `nvcc` | `gauss_jacobi_cuda` | `results_cuda.csv` |

Os alvos de GPU usam `GPU_ARCH=80` por padrão para a NVIDIA A100. Para recompilar com outra arquitetura, use um novo `BIN_DIR` ou execute `make clean` antes de compilar. O Makefile também permite ajustar os compiladores e as flags por `MPICC`, `NVCC`, `OMP_GPU_CC`, `MPI_CFLAGS`, `CUDA_CFLAGS` e `OMP_GPU_CFLAGS`.

Com os executáveis compilados e as matrizes preparadas, rode da raiz do projeto. As versões de GPU exigem um dispositivo e um driver compatíveis.

```bash
METHOD=1 MATRIX=2 OMP_NUM_THREADS=2 mpirun -np 2 ./bin/gauss_jacobi_mpi_omp
METHOD=2 MATRIX=2 ./bin/gauss_jacobi_omp_gpu
METHOD=3 MATRIX=2 ./bin/gauss_jacobi_cuda
```

| Variável | Uso |
| :--- | :--- |
| `METHOD` | ID da versão correspondente ao executável. |
| `MATRIX` | ID de uma matriz da suíte. |
| `MATRIX_PATH` e `RHS_PATH` | Caminhos de entradas próprias. Use as duas variáveis em vez de `MATRIX`. |
| `FIXED_ITERATIONS` | Inteiro positivo para definir o número de passos de uma execução. |
| `RESULT_CSV` | Caminho do CSV em um diretório existente. Execuções que usam o mesmo formato de CSV acrescentam uma linha por vez. |

Para entradas próprias, use uma matriz quadrada em formato Matrix Market `coordinate`, com entradas numéricas e diagonal finita de magnitude pelo menos $10^{-15}$. O vetor $b$ usa o cabeçalho `%%MatrixMarket matrix array integer general`, dimensão `N 1` e um inteiro entre `-100` e `100` por linha.

## Campanha no NPAD

No nó de login do NPAD, carregue os módulos que disponibilizam os compiladores da tabela e use Python 3.8 ou superior. O teste curto usa oito iterações em `add20` e inclui uma referência sequencial na partição GPU.

```bash
# Mostrar o plano da campanha
python3 scripts/npad_suite.py submit --dry-run

# Submeter o teste curto das quatro versões
python3 scripts/npad_suite.py submit --smoke

# Submeter a campanha completa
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

### Monitoramento da fila

Substitua o ID de exemplo pelo que o Slurm retornou. Na campanha completa, os arquivos `.out` e `.err` ficam no subdiretório `logs/` da campanha.

```bash
job_id=123456
squeue -u "$USER"
sacct -X -j "$job_id" --format=JobID,State,Elapsed,Timelimit,NodeList
```

### Jobs sequenciais avulsos

```bash
# Submeter um job sequencial
make all data
sbatch --export=ALL,METHOD=0,MATRIX=0 scripts/job_seq.sh

# Submeter a campanha sequencial na partição amd-3tb
bash scripts/submit_seq_suite.sh
```

Os logs do job avulso ficam em `output/` e `errors/`. A campanha sequencial é um array de 40 tarefas, com 10 repetições por matriz e até quatro tarefas simultâneas. Cada tarefa usa um núcleo, 2 GB de RAM e tem limite de seis horas.

O script informa o ID do array e o diretório em `results/seq-suite/`. As repetições de cada matriz usam a mesma cópia do vetor $b$. O diretório contém os logs do Slurm e um CSV por repetição concluída, em `matrix-<MATRIX>/rep-<N>/results_seq.csv`.

Para reenviar somente uma tarefa que atingiu o limite de tempo, use o diretório da submissão original e ajuste o índice e o limite conforme os recursos da partição.

```bash
run_dir="$PWD/results/seq-suite/run.XXXXXX"
sbatch --chdir="$run_dir" --array=17 --time=12:00:00 "$run_dir/job_seq_suite.sh"
```

## Método e código

Cada superpasso calcula $x^{(k+1)}$ a partir do vetor $x^{(k)}$. As linhas podem ser calculadas em paralelo porque todas leem os valores da iteração anterior.

$$x_i^{(k+1)} = \frac{1}{A_{ii}}\left(b_i - \sum_{j \ne i} A_{ij}x_j^{(k)}\right)$$

As quatro versões partem de $x^{(0)}=0$. Por padrão, param quando a variação escalada $\|x^{(k+1)}-x^{(k)}\|_\infty / \max(1,\|x^{(k+1)}\|_\infty)$ fica abaixo de $10^{-12}$ ou ao atingir 1 bilhão de iterações. O CSV registra o motivo da parada, a variação final e o resíduo $\|Ax-b\|_\infty$, calculado após a medição do solver. Uma variação ou um resíduo com valor infinito ou indefinido gera o status `FALHA NUMÉRICA`.

| Implementação | Distribuição do trabalho |
| :--- | :--- |
| [Sequencial](src/methods/gauss_jacobi_seq.c) | Uma thread percorre todas as linhas do CSR. |
| [MPI + OpenMP](src/methods/gauss_jacobi_mpi_omp.c) | Os processos MPI recebem blocos de linhas. As threads OpenMP calculam as linhas locais e as coletivas MPI distribuem o novo vetor e combinam os máximos de parada. |
| [OpenMP em GPU](src/methods/gauss_jacobi_omp_gpu.c) | Uma região `target` calcula as linhas na GPU e reduz os máximos de parada a cada passo. |
| [CUDA](src/methods/gauss_jacobi_cuda.cu) | Um kernel calcula as linhas e outro reduz os máximos parciais dos blocos. |

A leitura de dados, o CSR e a geração dos CSVs estão em [src/common/](src/common), com as interfaces em [include/](include). A automação da campanha, os jobs e a coleta estão em [scripts/](scripts).

**Discentes** · Caio Justino, João Lucas e Liriel Felix.
