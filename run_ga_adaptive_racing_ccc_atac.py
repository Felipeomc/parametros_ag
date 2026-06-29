#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_ga_adaptive_racing.py

Configuração automática de parâmetros do Genetic Algorithm para formação de equipes,
usando racing adaptativo inspirado em Iterated Racing.

Características principais:
- sem OFAT;
- sem Random Search puro;
- usa amostragem inicial diversificada + eliminação progressiva + intensificação local;
- reaproveita engine.run_ga_com_config();
- força o avaliador surrogate: Pipeline.evaluate_teams_sur.avaliar_equipe_surrogate;
- usa múltiplos projetos alvo;
- separa treino, validação e teste;
- salva CSV incremental e permite retomar execução interrompida;
- compara a melhor configuração contra o baseline em projetos de teste.

Uso esperado, dentro da pasta do experimento, por exemplo:
    python run_ga_adaptive_racing.py

Opções úteis:
    python run_ga_adaptive_racing.py --quick
    python run_ga_adaptive_racing.py --restart
    python run_ga_adaptive_racing.py --target-projects target_projects.json

Observação:
Coloque este script em uma pasta dentro do projeto STFP, como nos scripts F0/F1/F2/F3,
de modo que seja possível importar Algorithms.GA.engine e Pipeline.evaluate_teams_sur.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, Iterable, List, Tuple


# ============================================================
# 1. CONFIGURAÇÃO DO EXPERIMENTO
# ============================================================

GLOBAL_SEED = 2026
random.seed(GLOBAL_SEED)

# Baseline reaproveitado dos seus scripts F0/F1/F2/F3.
BASELINE_CONFIG: Dict[str, Any] = {
    "population_size": 100,
    "generations": 100,
    "elitism_count": 1,
    "mutation_rate": 0.05,
    "crossover_rate": 1.0,
    "stable_gens": 10,
    "crossover_operator": "ccc",
}

# Espaço de busca. Mantém o baseline dentro do espaço e evita extremos muito agressivos.
PARAM_SPACE: Dict[str, List[Any]] = {
    "population_size": [30, 50, 80, 100, 150, 200],
    "generations": [30, 50, 100, 150, 200],
    "elitism_count": [0, 1, 2, 3, 5],
    "mutation_rate": [0.005, 0.010, 0.020, 0.050, 0.080, 0.100],
    "crossover_rate": [0.60, 0.80, 0.90, 1.00],
    "stable_gens": [3, 5, 10, 15, 20],
    "crossover_operator": ["ccc"],
}

# Orçamento padrão. É mais robusto que seus scripts anteriores, mas ainda controlável.
DEFAULT_BUDGET = {
    # Orçamento reduzido para executar ainda hoje.
    # Mantém todas as fases do racing adaptativo, mas reduz o número de configs e seeds.
    "max_initial_configs": 12,

    "stage_1_seeds": list(range(1, 2)),     # 1 seed
    "stage_2_seeds": list(range(1, 2)),     # 1 seed
    "stage_3_seeds": [],                    # Stage 3 pulado
    "final_seeds": list(range(1, 6)),       # 5 seeds

    "stage_1_train_projects": 5,

    "keep_stage_1": 0.50,
    "keep_stage_2": 0.40,
    "keep_stage_3": 0.30,

    "elites_stage_1": 3,
    "elites_stage_2": 2,

    "neighbors_per_elite_stage_1": 1,
    "neighbors_per_elite_stage_2": 1,
}

# Orçamento reduzido apenas para teste de funcionamento do pipeline.
QUICK_BUDGET = {
    "max_initial_configs": 8,
    "stage_1_seeds": list(range(1, 3)),     # 2 seeds
    "stage_2_seeds": list(range(1, 4)),     # 3 seeds
    "stage_3_seeds": list(range(1, 5)),     # 4 seeds
    "final_seeds": list(range(1, 6)),       # 5 seeds
    "stage_1_train_projects": 2,
    "keep_stage_1": 0.50,
    "keep_stage_2": 0.50,
    "keep_stage_3": 0.50,
    "elites_stage_1": 2,
    "elites_stage_2": 2,
    "neighbors_per_elite_stage_1": 1,
    "neighbors_per_elite_stage_2": 1,
}

RUN_FIELDS = [
    "stage",
    "config_id",
    "project_id",
    "project_name",
    "seed",
    "fitness_final",
    "AT_cont",
    "AC_cont",
    "dom_score",
    "eco_score",
    "ling_score",
    "tempo_segundos",
    "gens_executed",
    "stop_reason",
    "best_team_json",
    "config_json",
    "timestamp",
]


# ============================================================
# 2. ARGUMENTOS E RESOLUÇÃO DE CAMINHOS
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Adaptive Racing para configuração de parâmetros do GA."
    )
    parser.add_argument(
        "--target-projects",
        type=str,
        default=None,
        help="Caminho para target_projects.json. Se omitido, procura na pasta do script.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Diretório de saída. Padrão: adaptive_racing_results na pasta do script.",
    )
    parser.add_argument(
        "--project-root",
        type=str,
        default=None,
        help="Raiz do projeto STFP. Se omitido, tenta detectar automaticamente.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Executa orçamento reduzido para testar se o pipeline está funcionando.",
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Apaga resultados anteriores do diretório de saída antes de iniciar.",
    )
    parser.add_argument(
        "--max-initial-configs",
        type=int,
        default=None,
        help="Sobrescreve o número de configurações iniciais.",
    )
    return parser.parse_args()


def detect_project_root(script_dir: Path, cli_project_root: str | None) -> Path:
    if cli_project_root:
        root = Path(cli_project_root).resolve()
        if not (root / "Algorithms").exists():
            raise RuntimeError(f"project-root informado não parece conter Algorithms/: {root}")
        return root

    candidates = [
        script_dir,
        script_dir.parent,
        script_dir.parent.parent,
    ]

    for candidate in candidates:
        if (candidate / "Algorithms").exists() and (candidate / "Pipeline").exists():
            return candidate.resolve()

    raise RuntimeError(
        "Não consegui detectar a raiz do projeto STFP. "
        "Execute o script dentro do projeto ou use --project-root CAMINHO."
    )


def resolve_target_projects_path(script_dir: Path, cli_path: str | None) -> Path:
    if cli_path:
        path = Path(cli_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Arquivo de projetos alvo não encontrado: {path}")
        return path

    candidates = [
        script_dir / "target_projects.json",
        script_dir / "target_projects(1).json",
        script_dir.parent / "target_projects.json",
        script_dir.parent / "target_projects(1).json",
    ]

    for path in candidates:
        if path.exists():
            return path.resolve()

    raise FileNotFoundError(
        "Não encontrei target_projects.json nem target_projects(1).json. "
        "Use --target-projects CAMINHO."
    )


def prepare_output_dir(script_dir: Path, cli_output_dir: str | None, restart: bool) -> Path:
    out = Path(cli_output_dir).resolve() if cli_output_dir else script_dir / "adaptive_racing_results"

    if restart and out.exists():
        shutil.rmtree(out)

    out.mkdir(parents=True, exist_ok=True)
    return out.resolve()


# ============================================================
# 3. IMPORTAÇÃO SEGURA DO ENGINE E SURROGATE
# ============================================================

def import_project_modules(project_root: Path):
    """
    Importa os módulos do projeto protegendo contra o argparse interno do engine.py.
    O engine.py faz parser.parse_args() no import; por isso limpamos sys.argv temporariamente.
    """
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    original_argv = sys.argv[:]
    try:
        sys.argv = [sys.argv[0]]

        try:
            import Feature_Extraction.Dimension_Scoring.dimension_scoring as _ds
            _ds.DEBUG_DIM = False
        except Exception:
            pass

        import Algorithms.GA.engine as engine
        from Pipeline.evaluate_teams_sur import avaliar_equipe_surrogate

        engine.avaliar_equipe = avaliar_equipe_surrogate
        return engine
    finally:
        sys.argv = original_argv


@contextlib.contextmanager
def silent_stdout():
    original_stdout = sys.stdout
    try:
        with open(os.devnull, "w", encoding="utf-8") as devnull:
            sys.stdout = devnull
            yield
    finally:
        sys.stdout = original_stdout


# ============================================================
# 4. LEITURA DOS PROJETOS ALVO
# ============================================================

def load_projects(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    projects = data.get("projects", [])
    if not projects:
        raise ValueError("O arquivo de projetos alvo não contém a chave 'projects' ou está vazio.")

    required = {"id", "name", "team_size", "dominio", "ecossistema", "linguagens"}
    for p in projects:
        missing = required - set(p.keys())
        if missing:
            raise ValueError(f"Projeto {p.get('id', '<sem id>')} sem campos obrigatórios: {missing}")

    return projects


def split_projects_ordered(projects: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Split fixo e reprodutível.
    Para 12 projetos: treino P1-P8, validação P9-P10, teste P11-P12.
    """
    n = len(projects)
    if n < 4:
        raise ValueError("Use pelo menos 4 projetos para separar treino, validação e teste.")

    n_train = max(1, int(round(n * 0.70)))
    n_val = max(1, int(round(n * 0.15)))

    if n_train + n_val >= n:
        n_train = n - 2
        n_val = 1

    train = projects[:n_train]
    validation = projects[n_train:n_train + n_val]
    test = projects[n_train + n_val:]

    if not test:
        test = validation[:]

    return train, validation, test


def project_payload(project: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "dominio": project["dominio"],
        "ecossistema": project["ecossistema"],
        "linguagens": project["linguagens"],
    }


# ============================================================
# 5. CONFIGURAÇÕES CANDIDATAS
# ============================================================

def canonical_config(config: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "population_size": int(config["population_size"]),
        "generations": int(config["generations"]),
        "elitism_count": int(config["elitism_count"]),
        "mutation_rate": float(config["mutation_rate"]),
        "crossover_rate": float(config["crossover_rate"]),
        "stable_gens": int(config["stable_gens"]),
        "crossover_operator": str(config["crossover_operator"]),
    }


def config_key(config: Dict[str, Any]) -> str:
    return json.dumps(canonical_config(config), sort_keys=True, ensure_ascii=False)


def config_id(config: Dict[str, Any]) -> str:
    digest = hashlib.sha1(config_key(config).encode("utf-8")).hexdigest()[:12]
    return f"C_{digest}"


def sample_config(rng: random.Random) -> Dict[str, Any]:
    return canonical_config({k: rng.choice(v) for k, v in PARAM_SPACE.items()})


def generate_initial_configs(n: int) -> List[Dict[str, Any]]:
    rng = random.Random(GLOBAL_SEED)
    configs = [canonical_config(BASELINE_CONFIG)]
    seen = {config_key(BASELINE_CONFIG)}

    while len(configs) < n:
        candidate = sample_config(rng)
        key = config_key(candidate)
        if key not in seen:
            configs.append(candidate)
            seen.add(key)

    return configs


def mutate_config(config: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
    """
    Gera uma configuração vizinha, alterando 1 ou 2 parâmetros.
    Para parâmetros numéricos, prefere níveis próximos; para categóricos, troca categoria.
    """
    cfg = canonical_config(config)
    params = list(PARAM_SPACE.keys())
    n_changes = rng.choice([1, 1, 1, 2])

    for param in rng.sample(params, n_changes):
        values = PARAM_SPACE[param]
        current = cfg[param]

        if current in values:
            idx = values.index(current)
        else:
            idx = rng.randrange(len(values))

        if isinstance(values[0], (int, float)):
            candidate_indices = sorted(set([
                max(0, idx - 1),
                min(len(values) - 1, idx + 1),
                max(0, idx - 2),
                min(len(values) - 1, idx + 2),
            ]))
            new_value = values[rng.choice(candidate_indices)]
            if new_value == current and len(values) > 1:
                alternatives = [v for v in values if v != current]
                new_value = rng.choice(alternatives)
        else:
            alternatives = [v for v in values if v != current]
            new_value = rng.choice(alternatives) if alternatives else current

        cfg[param] = new_value

    return canonical_config(cfg)


def generate_neighbors(
    elite_configs: List[Dict[str, Any]],
    neighbors_per_elite: int,
    existing_configs: Iterable[Dict[str, Any]],
    stage_seed: int,
) -> List[Dict[str, Any]]:
    rng = random.Random(stage_seed)
    seen = {config_key(c) for c in existing_configs}
    neighbors: List[Dict[str, Any]] = []

    for elite in elite_configs:
        created = 0
        attempts = 0
        while created < neighbors_per_elite and attempts < 100:
            attempts += 1
            candidate = mutate_config(elite, rng)
            key = config_key(candidate)
            if key not in seen:
                neighbors.append(candidate)
                seen.add(key)
                created += 1

    return neighbors


# ============================================================
# 6. CSV INCREMENTAL E CACHE DE EXECUÇÕES
# ============================================================

def ensure_csv_header(path: Path):
    if not path.exists():
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=RUN_FIELDS).writeheader()


def append_row(path: Path, row: Dict[str, Any]):
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RUN_FIELDS)
        writer.writerow({k: row.get(k, "") for k in RUN_FIELDS})


def read_existing_runs(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []

    rows = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                row["seed"] = int(row["seed"])
                row["fitness_final"] = float(row["fitness_final"])
                row["tempo_segundos"] = float(row["tempo_segundos"])
                row["gens_executed"] = int(float(row["gens_executed"]))
                for _k in ("AT_cont", "AC_cont", "dom_score", "eco_score", "ling_score"):
                    if _k in row and row[_k] != "":
                        row[_k] = float(row[_k])
            except Exception:
                pass
            rows.append(row)
    return rows


def build_run_index(rows: List[Dict[str, Any]]) -> Dict[Tuple[str, str, int], Dict[str, Any]]:
    index = {}
    for row in rows:
        try:
            key = (str(row["config_id"]), str(row["project_id"]), int(row["seed"]))
            index[key] = row
        except Exception:
            continue
    return index


# ============================================================
# 7. EXECUÇÃO DO GA
# ============================================================

def run_one_ga(engine, project: Dict[str, Any], config: Dict[str, Any], seed: int) -> Dict[str, Any]:
    cfg = canonical_config(config)

    engine.ELITISMO = int(cfg["elitism_count"])

    t0 = time.perf_counter()
    with silent_stdout():
        result = engine.run_ga_com_config(
            PROJETO_ALVO_EXTERNO=project_payload(project),
            team_size=int(project["team_size"]),
            pop_size=int(cfg["population_size"]),
            geracoes=int(cfg["generations"]),
            seed=int(seed),
            crossover_rate=float(cfg["crossover_rate"]),
            mutation_rate=float(cfg["mutation_rate"]),
            stable_gens=int(cfg["stable_gens"]),
            crossover_operator=str(cfg["crossover_operator"]),
            verbose=False,
            report=False,
            log_eval=False,
        )
    elapsed = time.perf_counter() - t0

    best_team = result.get("best_team", [])

    # Reavalia a melhor equipe para registrar componentes interpretáveis
    # do avaliador surrogate. O GA otimiza media_AE, mas para análise da tese
    # também é útil salvar AT_cont e AC_cont.
    at_cont = ""
    ac_cont = ""
    dom_score = ""
    eco_score = ""
    ling_score = ""

    if best_team:
        try:
            with silent_stdout():
                eval_res = engine.avaliar_equipe(
                    best_team,
                    project_payload(project),
                    log=False
                )

            at_cont = eval_res.get("AT_cont", "")
            ac_cont = eval_res.get("AC_cont", "")

            scores = eval_res.get("scores", {}) if isinstance(eval_res, dict) else {}
            if isinstance(scores, dict):
                dom_score = scores.get("dominio", {}).get("score", "")
                eco_score = scores.get("ecossistema", {}).get("score", "")
                ling_score = scores.get("linguagens", {}).get("score", "")

        except Exception:
            # Não interrompe o experimento por causa de métricas auxiliares.
            # O fitness principal continua sendo o best_fitness retornado pelo GA.
            pass

    return {
        "fitness": float(result["best_fitness"]),
        "AT_cont": at_cont,
        "AC_cont": ac_cont,
        "dom_score": dom_score,
        "eco_score": eco_score,
        "ling_score": ling_score,
        "time": float(elapsed),
        "gens_executed": int(result.get("gens_executed", 0)),
        "stop_reason": str(result.get("stop_reason", "")),
        "best_team": best_team,
    }


def evaluate_configs(
    engine,
    configs: List[Dict[str, Any]],
    projects: List[Dict[str, Any]],
    seeds: List[int],
    stage_name: str,
    all_runs_path: Path,
    run_index: Dict[Tuple[str, str, int], Dict[str, Any]],
    all_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    stage_rows: List[Dict[str, Any]] = []
    total = len(configs) * len(projects) * len(seeds)
    counter = 0

    print(f"\n[{stage_name}] configs={len(configs)} projetos={len(projects)} seeds={len(seeds)} runs_planejados={total}")

    for config in configs:
        cfg = canonical_config(config)
        cid = config_id(cfg)
        cfg_json = config_key(cfg)

        for project in projects:
            pid = str(project["id"])

            for seed in seeds:
                counter += 1
                idx_key = (cid, pid, int(seed))

                if idx_key in run_index:
                    existing = dict(run_index[idx_key])
                    stage_rows.append(existing)
                    continue

                result = run_one_ga(engine, project, cfg, int(seed))

                row = {
                    "stage": stage_name,
                    "config_id": cid,
                    "project_id": pid,
                    "project_name": project.get("name", ""),
                    "seed": int(seed),
                    "fitness_final": round(result["fitness"], 8),
                    "AT_cont": result["AT_cont"],
                    "AC_cont": result["AC_cont"],
                    "dom_score": result["dom_score"],
                    "eco_score": result["eco_score"],
                    "ling_score": result["ling_score"],
                    "tempo_segundos": round(result["time"], 4),
                    "gens_executed": int(result["gens_executed"]),
                    "stop_reason": result["stop_reason"],
                    "best_team_json": json.dumps(result["best_team"], ensure_ascii=False),
                    "config_json": cfg_json,
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                }

                append_row(all_runs_path, row)
                run_index[idx_key] = row
                all_rows.append(row)
                stage_rows.append(row)

                print(
                    f"  [{counter:4d}/{total}] {stage_name} {cid} {pid} "
                    f"seed={seed:02d} fit={result['fitness']:.5f} "
                    f"gens={result['gens_executed']:3d} t={result['time']:.2f}s"
                )

    return stage_rows


# ============================================================
# 8. RANKING DAS CONFIGURAÇÕES
# ============================================================

def subset_rows(
    rows: List[Dict[str, Any]],
    configs: List[Dict[str, Any]],
    projects: List[Dict[str, Any]],
    seeds: List[int] | None = None,
) -> List[Dict[str, Any]]:
    config_ids = {config_id(c) for c in configs}
    project_ids = {str(p["id"]) for p in projects}
    seed_set = set(int(s) for s in seeds) if seeds is not None else None

    out = []
    for row in rows:
        try:
            if row["config_id"] not in config_ids:
                continue
            if str(row["project_id"]) not in project_ids:
                continue
            if seed_set is not None and int(row["seed"]) not in seed_set:
                continue
            out.append(row)
        except Exception:
            continue
    return out


def rank_configs(rows: List[Dict[str, Any]], configs: List[Dict[str, Any]], projects: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    config_ids = {config_id(c): canonical_config(c) for c in configs}
    project_ids = [str(p["id"]) for p in projects]

    fitness_by_config_project: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    fitness_by_config: Dict[str, List[float]] = defaultdict(list)
    time_by_config: Dict[str, List[float]] = defaultdict(list)
    gens_by_config: Dict[str, List[int]] = defaultdict(list)

    for row in rows:
        try:
            cid = str(row["config_id"])
            pid = str(row["project_id"])
            if cid not in config_ids or pid not in project_ids:
                continue
            fit = float(row["fitness_final"])
            t = float(row["tempo_segundos"])
            g = int(float(row["gens_executed"]))
        except Exception:
            continue

        fitness_by_config_project[(cid, pid)].append(fit)
        fitness_by_config[cid].append(fit)
        time_by_config[cid].append(t)
        gens_by_config[cid].append(g)

    ranks_by_config: Dict[str, List[int]] = defaultdict(list)

    for pid in project_ids:
        project_scores = []
        for cid in config_ids:
            vals = fitness_by_config_project.get((cid, pid), [])
            if vals:
                project_scores.append((cid, mean(vals)))

        project_scores.sort(key=lambda x: x[1], reverse=True)

        for pos, (cid, _) in enumerate(project_scores, start=1):
            ranks_by_config[cid].append(pos)

    ranking = []
    for cid, cfg in config_ids.items():
        fits = fitness_by_config.get(cid, [])
        if not fits:
            continue

        ranks = ranks_by_config.get(cid, [])
        times = time_by_config.get(cid, [])
        gens = gens_by_config.get(cid, [])

        ranking.append({
            "config_id": cid,
            "config": cfg,
            "mean_rank": mean(ranks) if ranks else float("inf"),
            "mean_fitness": mean(fits),
            "std_fitness": pstdev(fits) if len(fits) > 1 else 0.0,
            "mean_time": mean(times) if times else 0.0,
            "mean_gens": mean(gens) if gens else 0.0,
            "n_runs": len(fits),
        })

    ranking.sort(key=lambda x: (
        x["mean_rank"],
        -x["mean_fitness"],
        x["std_fitness"],
        x["mean_time"],
    ))
    return ranking


def keep_best(ranking: List[Dict[str, Any]], keep_fraction: float, min_keep: int = 2) -> List[Dict[str, Any]]:
    if not ranking:
        return []
    n_keep = max(min_keep, math.ceil(len(ranking) * keep_fraction))
    return [item["config"] for item in ranking[:n_keep]]


def ranking_to_rows(ranking: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for pos, item in enumerate(ranking, start=1):
        row = {
            "position": pos,
            "config_id": item["config_id"],
            "mean_rank": round(item["mean_rank"], 6),
            "mean_fitness": round(item["mean_fitness"], 8),
            "std_fitness": round(item["std_fitness"], 8),
            "mean_time": round(item["mean_time"], 6),
            "mean_gens": round(item["mean_gens"], 6),
            "n_runs": item["n_runs"],
        }
        for k in PARAM_SPACE:
            row[k] = item["config"][k]
        rows.append(row)
    return rows


def write_rows_csv(path: Path, rows: List[Dict[str, Any]]):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# 9. COMPARAÇÃO FINAL BEST VS BASELINE
# ============================================================

def sign_test_p_value(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = 2.0 * sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))
    return min(1.0, p)


def cliffs_delta(a: List[float], b: List[float]) -> float:
    if not a or not b:
        return 0.0
    greater = 0
    lower = 0
    for x in a:
        for y in b:
            if x > y:
                greater += 1
            elif x < y:
                lower += 1
    return (greater - lower) / (len(a) * len(b))


def compare_best_vs_baseline(rows: List[Dict[str, Any]], best_config: Dict[str, Any]) -> Dict[str, Any]:
    best_id = config_id(best_config)
    baseline_id = config_id(BASELINE_CONFIG)

    best_values = []
    baseline_values = []
    best_by_pair = {}
    baseline_by_pair = {}

    same_as_baseline = best_id == baseline_id

    for row in rows:
        cid = str(row.get("config_id"))
        pair = (str(row.get("project_id")), int(row.get("seed")))
        fit = float(row.get("fitness_final"))

        if cid == best_id:
            best_values.append(fit)
            best_by_pair[pair] = fit

        if cid == baseline_id:
            baseline_values.append(fit)
            baseline_by_pair[pair] = fit

    if same_as_baseline:
        # A configuração selecionada é exatamente a baseline.
        # Usa as mesmas execuções para os dois lados da comparação.
        baseline_values = list(best_values)
        baseline_by_pair = dict(best_by_pair)

    wins = losses = ties = 0
    paired_diffs = []

    for pair, best_fit in best_by_pair.items():
        if pair not in baseline_by_pair:
            continue
        base_fit = baseline_by_pair[pair]
        diff = best_fit - base_fit
        paired_diffs.append(diff)
        if diff > 0:
            wins += 1
        elif diff < 0:
            losses += 1
        else:
            ties += 1

    best_mean = mean(best_values) if best_values else None
    baseline_mean = mean(baseline_values) if baseline_values else None
    absolute_gain = None if best_mean is None or baseline_mean is None else best_mean - baseline_mean
    relative_gain = None
    if baseline_mean not in (None, 0):
        relative_gain = 100.0 * (best_mean - baseline_mean) / baseline_mean

    return {
        "best_config_id": best_id,
        "baseline_config_id": baseline_id,
        "n_best_runs": len(best_values),
        "n_baseline_runs": len(baseline_values),
        "best_mean_fitness": best_mean,
        "baseline_mean_fitness": baseline_mean,
        "absolute_gain": absolute_gain,
        "relative_gain_percent": relative_gain,
        "best_std_fitness": pstdev(best_values) if len(best_values) > 1 else 0.0,
        "baseline_std_fitness": pstdev(baseline_values) if len(baseline_values) > 1 else 0.0,
        "paired_wins": wins,
        "paired_losses": losses,
        "paired_ties": ties,
        "paired_mean_diff": mean(paired_diffs) if paired_diffs else 0.0,
        "sign_test_p_value": sign_test_p_value(wins, losses),
        "cliffs_delta": cliffs_delta(best_values, baseline_values),
    }


# ============================================================
# 10. ARTEFATOS DE SAÍDA
# ============================================================

def save_json(path: Path, obj: Any):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def save_split(path: Path, train, validation, test):
    save_json(path, {
        "train": [{"id": p["id"], "name": p["name"]} for p in train],
        "validation": [{"id": p["id"], "name": p["name"]} for p in validation],
        "test": [{"id": p["id"], "name": p["name"]} for p in test],
    })


def save_method_summary(path: Path, best_config: Dict[str, Any], comparison: Dict[str, Any], budget: Dict[str, Any]):
    lines = []
    lines.append("CONFIGURAÇÃO AUTOMÁTICA DO GA — ADAPTIVE RACING")
    lines.append("=" * 70)
    lines.append("")
    lines.append("Método: racing adaptativo inspirado em Iterated Racing.")
    lines.append("Sem OFAT e sem Random Search puro.")
    lines.append("Critério de seleção: ranking médio por projeto, fitness médio, estabilidade e tempo.")
    lines.append("")
    lines.append("Melhor configuração:")
    for k, v in best_config.items():
        lines.append(f"  {k}: {v}")
    lines.append("")
    lines.append("Comparação contra baseline no conjunto de teste:")
    for k, v in comparison.items():
        lines.append(f"  {k}: {v}")
    lines.append("")
    lines.append("Orçamento utilizado:")
    for k, v in budget.items():
        if isinstance(v, list):
            lines.append(f"  {k}: {len(v)} seeds ({v[0]}..{v[-1]})" if v else f"  {k}: []")
        else:
            lines.append(f"  {k}: {v}")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ============================================================
# 11. PIPELINE PRINCIPAL
# ============================================================

def main():
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    budget = dict(QUICK_BUDGET if args.quick else DEFAULT_BUDGET)
    if args.max_initial_configs is not None:
        budget["max_initial_configs"] = int(args.max_initial_configs)

    output_dir = prepare_output_dir(script_dir, args.output_dir, args.restart)
    all_runs_path = output_dir / "all_runs.csv"
    ensure_csv_header(all_runs_path)

    target_projects_path = resolve_target_projects_path(script_dir, args.target_projects)
    project_root = detect_project_root(script_dir, args.project_root)

    print("\n[SETUP]")
    print(f"  project_root     : {project_root}")
    print(f"  target_projects  : {target_projects_path}")
    print(f"  output_dir       : {output_dir}")
    print(f"  quick            : {args.quick}")

    projects = load_projects(target_projects_path)
    train_projects, validation_projects, test_projects = split_projects_ordered(projects)
    save_split(output_dir / "project_split.json", train_projects, validation_projects, test_projects)

    print("\n[SPLIT]")
    print(f"  treino     : {[p['id'] for p in train_projects]}")
    print(f"  validação  : {[p['id'] for p in validation_projects]}")
    print(f"  teste      : {[p['id'] for p in test_projects]}")

    engine = import_project_modules(project_root)

    all_rows = read_existing_runs(all_runs_path)
    run_index = build_run_index(all_rows)

    print(f"\n[RESUME]")
    print(f"  execuções já registradas: {len(run_index)}")

    # --------------------------------------------------------
    # STAGE 1 — avaliação ampla e barata
    # --------------------------------------------------------
    initial_configs = generate_initial_configs(int(budget["max_initial_configs"]))
    stage_1_projects = train_projects[:min(int(budget["stage_1_train_projects"]), len(train_projects))]

    evaluate_configs(
        engine=engine,
        configs=initial_configs,
        projects=stage_1_projects,
        seeds=budget["stage_1_seeds"],
        stage_name="stage_1",
        all_runs_path=all_runs_path,
        run_index=run_index,
        all_rows=all_rows,
    )

    rows_1 = subset_rows(all_rows, initial_configs, stage_1_projects, budget["stage_1_seeds"])
    ranking_1 = rank_configs(rows_1, initial_configs, stage_1_projects)
    write_rows_csv(output_dir / "ranking_stage_1.csv", ranking_to_rows(ranking_1))

    survivors_1 = keep_best(ranking_1, float(budget["keep_stage_1"]), min_keep=4)
    elites_1 = [item["config"] for item in ranking_1[:int(budget["elites_stage_1"])]]
    neighbors_1 = generate_neighbors(
        elite_configs=elites_1,
        neighbors_per_elite=int(budget["neighbors_per_elite_stage_1"]),
        existing_configs=initial_configs,
        stage_seed=GLOBAL_SEED + 1,
    )
    configs_2 = survivors_1 + neighbors_1

    print(f"\n[STAGE 1 RESULT] avaliadas={len(initial_configs)} sobreviventes={len(survivors_1)} vizinhas={len(neighbors_1)} próximas={len(configs_2)}")

    # --------------------------------------------------------
    # STAGE 2 — mais projetos e mais seeds
    # --------------------------------------------------------
    evaluate_configs(
        engine=engine,
        configs=configs_2,
        projects=train_projects,
        seeds=budget["stage_2_seeds"],
        stage_name="stage_2",
        all_runs_path=all_runs_path,
        run_index=run_index,
        all_rows=all_rows,
    )

    rows_2 = subset_rows(all_rows, configs_2, train_projects, budget["stage_2_seeds"])
    ranking_2 = rank_configs(rows_2, configs_2, train_projects)
    write_rows_csv(output_dir / "ranking_stage_2.csv", ranking_to_rows(ranking_2))

    survivors_2 = keep_best(ranking_2, float(budget["keep_stage_2"]), min_keep=4)
    elites_2 = [item["config"] for item in ranking_2[:int(budget["elites_stage_2"])]]
    neighbors_2 = generate_neighbors(
        elite_configs=elites_2,
        neighbors_per_elite=int(budget["neighbors_per_elite_stage_2"]),
        existing_configs=initial_configs + configs_2,
        stage_seed=GLOBAL_SEED + 2,
    )
    configs_3 = survivors_2 + neighbors_2

    print(f"\n[STAGE 2 RESULT] avaliadas={len(configs_2)} sobreviventes={len(survivors_2)} vizinhas={len(neighbors_2)} próximas={len(configs_3)}")

    # --------------------------------------------------------
    # STAGE 3 — pulado por orçamento reduzido
    # --------------------------------------------------------
    # Para cumprir o prazo, os finalistas são selecionados diretamente
    # a partir do ranking do Stage 2.
    finalists = [item["config"] for item in ranking_2[:3]]

    # Mantém um arquivo ranking_stage_3.csv apenas para compatibilidade
    # com os artefatos finais, mas ele reflete os top-3 do Stage 2.
    write_rows_csv(output_dir / "ranking_stage_3.csv", ranking_to_rows(ranking_2[:3]))

    print(f"\n[STAGE 3 SKIPPED] finalistas={len(finalists)} selecionadas a partir do ranking_stage_2")

    # --------------------------------------------------------
    # VALIDAÇÃO — escolhe a melhor finalista fora do treino
    # --------------------------------------------------------
    evaluate_configs(
        engine=engine,
        configs=finalists,
        projects=validation_projects,
        seeds=budget["final_seeds"],
        stage_name="validation",
        all_runs_path=all_runs_path,
        run_index=run_index,
        all_rows=all_rows,
    )

    validation_rows = subset_rows(all_rows, finalists, validation_projects, budget["final_seeds"])
    validation_ranking = rank_configs(validation_rows, finalists, validation_projects)
    write_rows_csv(output_dir / "ranking_validation.csv", ranking_to_rows(validation_ranking))

    if not validation_ranking:
        raise RuntimeError("Nenhuma configuração finalista foi avaliada na validação.")

    best_config = validation_ranking[0]["config"]
    save_json(output_dir / "best_config.json", best_config)

    print("\n[BEST CONFIG]")
    print(json.dumps(best_config, indent=2, ensure_ascii=False))

    # --------------------------------------------------------
    # TESTE FINAL — melhor configuração vs baseline
    # --------------------------------------------------------
    test_configs = [best_config]
    if config_id(best_config) != config_id(BASELINE_CONFIG):
        test_configs.append(canonical_config(BASELINE_CONFIG))

    evaluate_configs(
        engine=engine,
        configs=test_configs,
        projects=test_projects,
        seeds=budget["final_seeds"],
        stage_name="test",
        all_runs_path=all_runs_path,
        run_index=run_index,
        all_rows=all_rows,
    )

    test_rows = subset_rows(all_rows, test_configs, test_projects, budget["final_seeds"])
    test_ranking = rank_configs(test_rows, test_configs, test_projects)
    write_rows_csv(output_dir / "ranking_test.csv", ranking_to_rows(test_ranking))

    comparison = compare_best_vs_baseline(test_rows, best_config)
    save_json(output_dir / "baseline_comparison.json", comparison)
    save_json(output_dir / "budget_used.json", budget)
    save_json(output_dir / "baseline_config.json", canonical_config(BASELINE_CONFIG))
    save_method_summary(output_dir / "method_summary.txt", best_config, comparison, budget)

    print("\n[COMPARAÇÃO FINAL]")
    print(json.dumps(comparison, indent=2, ensure_ascii=False))

    print("\n[ARQUIVOS GERADOS]")
    for name in [
        "all_runs.csv",
        "project_split.json",
        "ranking_stage_1.csv",
        "ranking_stage_2.csv",
        "ranking_stage_3.csv",
        "ranking_validation.csv",
        "ranking_test.csv",
        "best_config.json",
        "baseline_config.json",
        "baseline_comparison.json",
        "budget_used.json",
        "method_summary.txt",
    ]:
        print(f"  {output_dir / name}")


if __name__ == "__main__":
    main()
