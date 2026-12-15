#!/usr/bin/env python3
import argparse
from collections import defaultdict
import csv
from itertools import product
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile


PROJECT = Path(__file__).resolve().parent.parent
METHODS = {"seq": 0, "mpi_omp": 1, "omp_gpu": 2, "cuda": 3}
GPU_METHODS = ("omp_gpu", "cuda")
MATRICES = ("bcsstk21", "memplus", "add20", "thermal2")
LAYOUTS = ((1, 1, 1), (1, 1, 2), (1, 1, 4), (1, 1, 8), (1, 2, 4), (1, 4, 2), (2, 4, 2))
GPU_ARCHES = {"gpu-8-v100": "70", "gpu-4-a100": "80", "gpu-8-h100": "90", "gpu-4-h200": "90"}
SUMMARY_KEYS = ("experimento", "entrada", "passos_fixos", "metodo", "ambiente", "particao",
                "nos", "processos", "threads", "nucleos", "gpus")
SUMMARY_TIMES = ("tempo_solver_medio_s", "tempo_total_s", "tempo_preparo_solver_s",
                 "tempo_computacao_s", "tempo_comunicacao_s", "tempo_envio_gpu_s",
                 "tempo_retorno_gpu_s", "desequilibrio_calculo")


def positive_int(value):
    number = int(value)
    if not 0 < number <= 2147483647:
        raise argparse.ArgumentTypeError("informe um inteiro positivo de até 2147483647")
    return number


def plan(args):
    matrices = ("add20",) if args.smoke else MATRICES
    repetitions = 1 if args.smoke else args.repetitions
    real = [
        {"entrada": name, "matrix_id": MATRICES.index(name),
         "experimento": "smoke" if args.smoke else "forte",
         "passos_fixos": 8 if args.smoke else args.iterations if name == "thermal2" else 0}
        for name in matrices
    ]
    groups = {}

    def add_group(name, partition, layout, methods, inputs, gpu=False):
        nodes, processes, threads = layout
        groups[name] = {
            "partition": partition, "nodes": nodes, "processes": processes, "threads": threads,
            "gpu": gpu, "time": args.gpu_time if gpu else args.cpu_time, "methods": methods,
            "tasks": inputs,
        }

    add_group("seq", args.cpu_partition, (1, 1, 1), ["seq"], real)
    layouts = ((1, 2, 2),) if args.smoke else LAYOUTS
    for nodes, processes, threads in layouts:
        inputs = list(real)
        cores = processes * threads
        if not args.smoke:
            inputs.append({"entrada": f"grade-{cores}", "matrix_id": None, "experimento": "fraca",
                           "passos_fixos": args.iterations})
        add_group(f"mpi-{nodes}n-{processes}p-{threads}t", args.cpu_partition, (nodes, processes, threads),
                  ["mpi_omp"], inputs)

    # As duas versões GPU e o sequencial de referência usam a mesma alocação.
    add_group("gpu", args.gpu_partition, (1, 1, 1), ["seq", "omp_gpu", "cuda"], real, gpu=True)
    return {"groups": groups, "repetitions": repetitions, "parallel": args.parallel,
            "account": args.account, "slurm_mpi": args.slurm_mpi}


def generate_grid(run_dir, cores):
    width, height = 128, 128 * cores
    n = width * height
    nnz = n + 2 * ((width - 1) * height + (height - 1) * width)
    filename = f"grade-{cores}.mtx"
    with (run_dir / "data" / filename).open("w", encoding="utf-8") as matrix, \
         (run_dir / "data/bs" / filename).open("w", encoding="utf-8") as rhs:
        matrix.write(f"%%MatrixMarket matrix coordinate real general\n{n} {n} {nnz}\n")
        rhs.write(f"%%MatrixMarket matrix array integer general\n{n} 1\n")
        for row in range(n):
            i, j = divmod(row, width)
            neighbors = []
            if i > 0:
                neighbors.append(row - width)
            if j > 0:
                neighbors.append(row - 1)
            if j + 1 < width:
                neighbors.append(row + 1)
            if i + 1 < height:
                neighbors.append(row + width)
            matrix.write(f"{row + 1} {row + 1} 5\n")
            for col in neighbors:
                matrix.write(f"{row + 1} {col + 1} -1\n")
            rhs.write(f"{5 - len(neighbors)}\n")


def prepare_run(run_dir, manifest, gpu_arch):
    real = {task["entrada"] for group in manifest["groups"].values()
            for task in group["tasks"] if task["matrix_id"] is not None}
    weak_sizes = {group["processes"] * group["threads"] for group in manifest["groups"].values()
                  if any(task["experimento"] == "fraca" for task in group["tasks"])}
    (run_dir / "data/bs").mkdir(parents=True)
    (run_dir / "logs").mkdir()
    shutil.copy2(Path(__file__).resolve(), run_dir / "npad_suite.py")
    shutil.copy2(PROJECT / "scripts/job_npad.sh", run_dir / "job_npad.sh")
    (run_dir / "manifesto.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    targets = [f"data/{name}.mtx" for name in sorted(real)]
    build = ["make", "variants", f"BIN_DIR={run_dir.relative_to(PROJECT) / 'bin'}",
             f"GPU_ARCH={gpu_arch}", *targets]
    print("Compilando as quatro versões. Veja compilacao.log no diretório da campanha.", flush=True)
    with (run_dir / "compilacao.log").open("w", encoding="utf-8") as log:
        subprocess.run(build, cwd=PROJECT, check=True, stdout=log, stderr=subprocess.STDOUT)
    for name in sorted(real):
        for subdir in ("data", "data/bs"):
            source = Path(subdir) / f"{name}.mtx"
            shutil.copy2(PROJECT / source, run_dir / source)
    for cores in sorted(weak_sizes):
        generate_grid(run_dir, cores)


def sbatch(run_dir, manifest, name, resources, *arguments):
    job_token = "%A_%a" if any(option.startswith("--array=") for option in resources) else "%j"
    command = [
        "sbatch", "--parsable", "--export=ALL", f"--chdir={run_dir}", f"--job-name=jacobi-{name}",
        f"--output=logs/{name}-{job_token}.out", f"--error=logs/{name}-{job_token}.err", *resources,
    ]
    if manifest["account"]:
        command.append(f"--account={manifest['account']}")
    command.extend(["./job_npad.sh", *arguments])
    response = subprocess.check_output(command, cwd=run_dir, text=True).strip()
    job_id = response.split(";", 1)[0]
    if not job_id.isdecimal():
        raise ValueError(f"Resposta inesperada do sbatch: {response!r}")
    return job_id


def submit(args):
    manifest = plan(args)
    gpu_arch = args.gpu_arch or GPU_ARCHES.get(args.gpu_partition, "80")
    manifest["gpu_arch"] = gpu_arch
    groups = manifest["groups"]
    executions = 0
    for name, group in groups.items():
        count = len(group["tasks"])
        executions += count * len(group["methods"]) * manifest["repetitions"]
        print(f"{name:<17} {group['partition']:<12} {count:3} tarefas, "
              f"{group['nodes']} nó(s), {group['processes']} processo(s) × {group['threads']} thread(s)")
    print(f"{executions} execuções planejadas | GPU sm_{gpu_arch}", flush=True)
    if args.dry_run:
        return 0
    if shutil.which("sbatch") is None:
        print("O comando sbatch precisa estar disponível para submeter a campanha.", file=sys.stderr)
        return 1

    campaigns = PROJECT / "results/npad"
    campaigns.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run.", dir=campaigns))
    print(f"Diretório da campanha: {run_dir}", flush=True)
    try:
        prepare_run(run_dir, manifest, gpu_arch)
    except subprocess.CalledProcessError:
        print(f"Falha de compilação. Veja {run_dir / 'compilacao.log'}.", file=sys.stderr)
        return 1

    submitted = []
    failed = False
    with (run_dir / "jobs.csv").open("w", encoding="utf-8", newline="") as file:
        jobs = csv.writer(file)
        jobs.writerow(("grupo", "job_id", "submissao"))
        for name, group in groups.items():
            nodes, processes, threads = group["nodes"], group["processes"], group["threads"]
            resources = [
                f"--partition={group['partition']}", f"--nodes={nodes}", f"--ntasks={processes}",
                f"--ntasks-per-node={processes // nodes}", f"--cpus-per-task={threads}",
                f"--time={group['time']}", "--mem=2G",
                f"--array=0-{len(group['tasks']) - 1}%{manifest['parallel']}",
            ]
            if group["gpu"]:
                resources.append("--gres=gpu:1")
            try:
                job_id = sbatch(run_dir, manifest, name, resources, "task", name)
                submitted.append(job_id)
                jobs.writerow((name, job_id, "enviado"))
                print(f"{name} → {job_id}", flush=True)
            except (subprocess.CalledProcessError, OSError, ValueError) as error:
                print(f"Falha ao submeter {name}: {error}", file=sys.stderr)
                jobs.writerow((name, "", str(error)))
                failed = True
            file.flush()

        if submitted:
            try:
                dependency = "afterany:" + ":".join(submitted)
                resources = [f"--partition={args.cpu_partition}", "--nodes=1", "--ntasks=1",
                             "--cpus-per-task=1", "--time=00:10:00", "--mem=1G",
                             f"--dependency={dependency}"]
                job_id = sbatch(run_dir, manifest, "coleta", resources, "collect", ".")
                jobs.writerow(("coleta", job_id, "enviado"))
                print(f"Coleta automática → {job_id}", flush=True)
            except (subprocess.CalledProcessError, OSError, ValueError) as error:
                print(f"Falha ao agendar a coleta: {error}", file=sys.stderr)
                jobs.writerow(("coleta", "", str(error)))
                failed = True
        else:
            collect(run_dir)
    print(f"Resultados: {run_dir / 'resultados.csv'} e {run_dir / 'resumo.csv'}", flush=True)
    return int(failed)


def read_run(run_dir):
    return json.loads((run_dir / "manifesto.json").read_text(encoding="utf-8"))


def read_result(path):
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 1 or None in rows[0] or None in rows[0].values():
        raise ValueError(f"CSV incompleto: {path}")
    row = rows[0]
    for name in (*SUMMARY_TIMES, "iteracoes", "max_iter", "residuo_ax_b_inf"):
        float(row[name])
    if not row["convergencia"]:
        raise ValueError(f"Status ausente: {path}")
    return row


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    fd, name = tempfile.mkstemp(dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run_sample(result_path, command, env):
    if result_path.exists():
        try:
            read_result(result_path)
            return 0
        except (OSError, ValueError, KeyError):
            pass
    fd, temporary = tempfile.mkstemp(suffix=".csv", dir=result_path.parent)
    os.close(fd)
    env["RESULT_CSV"] = temporary
    try:
        subprocess.run(command, env=env, check=True)
        row = read_result(Path(temporary))
        row["job_slurm"] = os.environ.get("SLURM_ARRAY_JOB_ID", os.environ.get("SLURM_JOB_ID", ""))
        row["nos_alocados"] = os.environ.get("SLURM_JOB_NODELIST", "")
        write_csv(result_path, [row])
    except (subprocess.CalledProcessError, OSError, ValueError, KeyError) as error:
        result_path.with_suffix(".erro").write_text(f"{error}\n", encoding="utf-8")
        print(error, file=sys.stderr)
        return 1
    finally:
        Path(temporary).unlink(missing_ok=True)
    return 0


def run_task(name):
    run_dir = Path.cwd()
    manifest = read_run(run_dir)
    group = manifest["groups"][name]
    index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    if not 0 <= index < len(group["tasks"]):
        raise ValueError(f"Tarefa {index} fora do intervalo de {name}")
    task = group["tasks"][index]
    nodes, processes, threads = group["nodes"], group["processes"], group["threads"]
    base_env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE",
                    OMP_PROC_BIND="close", OMP_PLACES="cores", LC_NUMERIC="C")
    for key in ("METHOD", "MATRIX", "MATRIX_PATH", "RHS_PATH", "FIXED_ITERATIONS", "EXPECTED_MPI_PROCESSES"):
        base_env.pop(key, None)
    if task["matrix_id"] is None:
        filename = f"{task['entrada']}.mtx"
        base_env.update(MATRIX_PATH=f"data/{filename}", RHS_PATH=f"data/bs/{filename}")
    else:
        base_env["MATRIX"] = str(task["matrix_id"])
    if task["passos_fixos"]:
        base_env["FIXED_ITERATIONS"] = str(task["passos_fixos"])

    failed = 0
    for repetition, method in product(range(1, manifest["repetitions"] + 1), group["methods"]):
        result_dir = run_dir / "raw" / name / str(index) / f"rep-{repetition}"
        result_dir.mkdir(parents=True, exist_ok=True)
        result_path = result_dir / f"{method}.csv"
        env = dict(base_env, METHOD=str(METHODS[method]))
        command = ["srun", "--kill-on-bad-exit=1", "--cpu-bind=cores", f"--nodes={nodes}",
                   f"--ntasks={processes}", f"--ntasks-per-node={processes // nodes}", f"--cpus-per-task={threads}"]
        if method == "mpi_omp":
            command.append(f"--mpi={manifest['slurm_mpi']}")
            env["EXPECTED_MPI_PROCESSES"] = str(processes)
        if method == "omp_gpu":
            env["OMP_TARGET_OFFLOAD"] = "MANDATORY"
        command.append(f"./bin/gauss_jacobi_{method}")
        print(f"{name}/{index} {method} {task['entrada']} repetição {repetition}", flush=True)
        failed |= run_sample(result_path, command, env)
    return failed


def result_rows(run_dir, manifest):
    for name, group in manifest["groups"].items():
        for index, task in enumerate(group["tasks"]):
            for repetition, method in product(range(1, manifest["repetitions"] + 1), group["methods"]):
                source = run_dir / "raw" / name / str(index) / f"rep-{repetition}" / f"{method}.csv"
                row = {
                    "experimento": task["experimento"], "entrada": task["entrada"],
                    "repeticao": repetition, "passos_fixos": task["passos_fixos"],
                    "metodo": method, "ambiente": "gpu" if group["gpu"] else "cpu",
                    "particao": group["partition"], "nos": group["nodes"],
                    "processos": group["processes"], "threads": group["threads"],
                    "nucleos": group["processes"] * group["threads"], "gpus": int(method in GPU_METHODS),
                    "grupo": name, "tarefa_array": index, "estado": "sem_csv", "detalhe": "",
                }
                try:
                    result = read_result(source)
                    row.update(result)
                    converged = result["convergencia"] == "CONVERGIU" and not task["passos_fixos"]
                    fixed = (result["convergencia"] == "ITERAÇÕES FIXAS"
                             and int(result["iteracoes"]) == task["passos_fixos"] > 0)
                    solver_time = float(result["tempo_solver_medio_s"])
                    if (converged or fixed) and math.isfinite(float(result["residuo_ax_b_inf"])) \
                            and math.isfinite(solver_time) and solver_time > 0.0:
                        row["estado"] = "ok"
                    else:
                        row["estado"] = "resultado_invalido"
                        row["detalhe"] = result["convergencia"]
                except FileNotFoundError:
                    error_path = source.with_suffix(".erro")
                    if error_path.is_file():
                        row["estado"] = "erro_execucao"
                        row["detalhe"] = error_path.read_text(encoding="utf-8").strip()
                except (OSError, ValueError, KeyError) as error:
                    row["estado"] = "csv_invalido"
                    row["detalhe"] = str(error)
                yield row


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[name] for name in SUMMARY_KEYS)].append(row)
    summaries = []
    by_layout = {}
    for key, samples in groups.items():
        row = dict(zip(SUMMARY_KEYS, key))
        valid = [sample for sample in samples if sample["estado"] == "ok"]
        row.update(repeticoes_previstas=len(samples), repeticoes_validas=len(valid))
        solver_times = [float(sample["tempo_solver_medio_s"]) for sample in valid]
        if solver_times:
            row["mediana_solver_s"] = statistics.median(solver_times)
            row["desvio_solver_s"] = statistics.stdev(solver_times) if len(solver_times) > 1 else 0.0
            row["residuo_max"] = max(float(sample["residuo_ax_b_inf"]) for sample in valid)
            for field in SUMMARY_TIMES:
                row[f"media_{field}"] = statistics.mean(float(sample[field]) for sample in valid)
        lookup = ("experimento", "entrada", "metodo", "ambiente", "particao", "nos", "processos", "threads")
        by_layout[tuple(row[field] for field in lookup)] = row.get("mediana_solver_s")
        summaries.append(row)

    for row in summaries:
        current = row.get("mediana_solver_s")
        regime, name, method, environment, partition = (
            row[k] for k in ("experimento", "entrada", "metodo", "ambiente", "particao"))
        seq = by_layout.get((regime, name, "seq", environment, partition, 1, 1, 1))
        hybrid_one = by_layout.get(("forte", name, "mpi_omp", environment, partition, 1, 1, 1))
        weak_one = by_layout.get(("fraca", "grade-1", "mpi_omp", environment, partition, 1, 1, 1))
        omp_gpu = by_layout.get((regime, name, "omp_gpu", environment, partition, 1, 1, 1))
        row["speedup_vs_seq"] = seq / current if seq and current else ""
        row["eficiencia_cpu"] = seq / (current * row["nucleos"]) if seq and current and not row["gpus"] else ""
        row["speedup_forte_mpi"] = hybrid_one / current if current and hybrid_one and method == "mpi_omp" \
            and regime == "forte" else ""
        row["eficiencia_forte_mpi"] = row["speedup_forte_mpi"] / row["nucleos"] if row["speedup_forte_mpi"] else ""
        row["eficiencia_fraca_mpi"] = weak_one / current if current and weak_one and regime == "fraca" else ""
        row["speedup_cuda_vs_omp_gpu"] = omp_gpu / current if current and omp_gpu and method == "cuda" else ""
    return summaries


def collect(run_dir):
    rows = list(result_rows(run_dir, read_run(run_dir)))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    pending = [row for row in rows if row["estado"] != "ok"]
    write_csv(run_dir / "resultados.csv", rows, fields)
    write_csv(run_dir / "resumo.csv", summarize(rows))
    write_csv(run_dir / "pendencias.csv", pending, fields)
    print(f"Coleta: {len(rows) - len(pending)}/{len(rows)} execuções válidas em {run_dir}")
    return int(bool(pending))


def main():
    parser = argparse.ArgumentParser(description="Submete e consolida a campanha Gauss–Jacobi no NPAD.")
    commands = parser.add_subparsers(dest="command", required=True)
    submission = commands.add_parser("submit", help="compila, prepara os dados e submete o Slurm")
    submission.add_argument("--cpu-partition", default="amd-512")
    submission.add_argument("--gpu-partition", default="gpu-4-a100")
    submission.add_argument("--gpu-arch", type=positive_int)
    submission.add_argument("--account")
    submission.add_argument("--cpu-time", default="01:30:00")
    submission.add_argument("--gpu-time", default="01:00:00")
    submission.add_argument("--slurm-mpi", default="pmix")
    submission.add_argument("--parallel", type=positive_int, default=2, help="tarefas simultâneas por array")
    submission.add_argument("--repetitions", type=positive_int, default=3, help="repetições por configuração")
    submission.add_argument("--iterations", type=positive_int, default=1000, help="passos da thermal2 e da escala fraca")
    submission.add_argument("--smoke", action="store_true", help="executa as quatro versões na add20 com oito passos")
    submission.add_argument("--dry-run", action="store_true", help="exibe o plano da campanha")
    collection = commands.add_parser("collect", help="consolida os resultados disponíveis")
    collection.add_argument("run_dir", type=Path)
    task = commands.add_parser("task", help="executa a tarefa do array indicada pelo Slurm")
    task.add_argument("group")
    args = parser.parse_args()
    try:
        if args.command == "submit":
            return submit(args)
        if args.command == "collect":
            return collect(args.run_dir.resolve())
        return run_task(args.group)
    except (OSError, ValueError, KeyError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
