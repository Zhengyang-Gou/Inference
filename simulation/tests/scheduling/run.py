"""Run the versioned scheduling regression and save its evidence on the server."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

SUITE = Path(__file__).resolve().parent
SIM = SUITE.parents[1]
REPO = SIM.parent
sys.path[:0] = [str(SIM / "src"), str(SIM)]

from inference_sim.bridge import load_default_library, load_ns3_library
from inference_sim.communication import load_planner_library
from inference_sim.contracts import SimulationError
from inference_sim.metrics.runinfo import CommandRecord, build_meta, collect_environment, now_shanghai, write_json
from inference_sim.metrics.source_manifest import build_source_manifest, hash_file, hash_files

from cases import build_cases, build_prefix_smoke_cases, validate
import test_prefix_cache
import test_prefix_scheduling
import test_scheduling


def create_run(started):
    base = SIM / "tests"
    run = base / started.strftime("%Y-%m-%d_%H-%M-%S")
    try:
        run.mkdir()
    except FileExistsError:
        run = base / started.strftime("%Y-%m-%d_%H-%M-%S-%f")
        run.mkdir()
    for name in ("logs", "inputs", "results", "publication"):
        (run / name).mkdir()
    shutil.copytree(SUITE, run / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    return run


def execute(argv, log, *, timeout=None):
    started = now_shanghai()
    with log.open("w", encoding="utf-8") as stream:
        try:
            status = subprocess.run(
                argv, cwd=SIM, env={**os.environ, "PYTHONPATH": str(SIM / "src")},
                stdout=stream, stderr=subprocess.STDOUT, timeout=timeout,
            ).returncode
        except subprocess.TimeoutExpired:
            print(f"Timed out after {timeout} seconds", file=stream)
            status = 124
    return CommandRecord(argv, started, now_shanghai(), status, stdout_log=str(log), stderr_log=str(log))


def run_case(item, run, build_dir):
    name, case = item
    output = run / "results" / name
    log = run / "logs" / f"{name}.log"
    command = [
        sys.executable, "-B", "-m", "inference_sim", "run", "--scenario", str(case.scenario),
        "--build-dir", str(build_dir / case.backend), "--run-dir", str(output),
        "--network-backend", case.backend, "--prefix-cache-mode", case.prefix_cache_mode, *case.options,
    ]
    record = execute(command, log, timeout=240)
    result = {"expected_exit": case.exit_code, "exit": record.exit_code, "log": str(log.relative_to(run))}
    try:
        result.update(validate(name, case, output, log, record.exit_code))
    except (KeyError, OSError, ValueError) as error:
        result["failure"] = str(error)
    return name, result, record


def unit_tests(run):
    suite = unittest.TestSuite(
        unittest.defaultTestLoader.loadTestsFromModule(module)
        for module in (test_scheduling, test_prefix_cache, test_prefix_scheduling)
    )
    with (run / "logs/unit.log").open("w", encoding="utf-8") as stream:
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    if samples := getattr(test_scheduling.MacroTests, "solver_latency", None):
        write_json(run / "results/solver_latency.json", samples)
    return {
        "executed": result.testsRun,
        "passed": result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped),
        "failed": [str(test) for test, _ in (*result.failures, *result.errors)],
        "skipped": [str(test) for test, _ in result.skipped],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, help="reuse a directory with flowsim/ and ns3/ builds")
    parser.add_argument("--prefix-smoke", action="store_true",
                        help="run only the Stage M pd paper routing and SRPT smoke cases")
    parser.add_argument("--jobs", type=int, default=4, help="parallel jobs per native build")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    started = now_shanghai()
    run = create_run(started)
    print(run, flush=True)
    builds = args.build_dir.resolve() if args.build_dir else run / "build"
    commands = []
    summary = {"status": "failed", "build_dir": str(builds), "unit": {}, "cases": {}}
    source_files = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", "simulation/src", "simulation/configs", "simulation/profiles",
         "simulation/scripts", "simulation/astra-sim-alibabacloud", "simulation/SimCCL"],
        cwd=REPO, text=True,
    ).splitlines()
    source_files += [path for path in SUITE.rglob("*") if path.is_file() and "__pycache__" not in path.parts]
    manifest = build_source_manifest(
        repo=REPO, source_paths=source_files,
        build_options={"directory": str(builds), "reused": args.build_dir is not None, "jobs": args.jobs},
    )
    try:
        if not args.prefix_smoke:
            summary["unit"] = unit_tests(run)
        for target, directory, loader in (
            ("flowsim", "flowsim", load_default_library), ("ns3_bridge", "ns3", load_ns3_library),
        ):
            build = builds / directory
            if args.build_dir is None:
                record = execute(
                    ["bash", "scripts/build.sh", "-c", target, "--build-dir", str(build), "--jobs", str(args.jobs)],
                    run / "logs" / f"build_{target}.log",
                )
                commands.append(record)
                if record.exit_code:
                    raise ValueError(f"{target} build failed with exit {record.exit_code}")
            manifest["build"][target] = hash_files(REPO, (loader(build), load_planner_library(build)))

        make_cases = build_prefix_smoke_cases if args.prefix_smoke else build_cases
        cases = make_cases(run / "inputs")
        summary["planned"] = len(cases)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for name, result, record in pool.map(lambda item: run_case(item, run, builds), cases.items()):
                summary["cases"][name] = result
                commands.append(record)
                print(f"{name}: {result.get('failure', 'passed')}", flush=True)
        unit = summary["unit"]
        unit_passed = args.prefix_smoke or (unit["executed"] > 0 and not unit["failed"] and not unit["skipped"])
        if (unit_passed and len(summary["cases"]) == summary["planned"]
                and all("failure" not in result for result in summary["cases"].values())):
            summary["status"] = "passed"
    except (OSError, RuntimeError, SimulationError, ValueError) as error:
        summary["error"] = str(error)
        print(error, file=sys.stderr)
    finally:
        finished = now_shanghai()
        summary["executed"] = len(summary["cases"])
        summary["passed"] = sum("failure" not in result for result in summary["cases"].values())
        manifest_path = write_json(run / "source_manifest.json", manifest)
        digest = hash_file(manifest_path)
        write_json(run / "summary.json", summary)
        purpose = ("Verify Stage M pd paper routing and SRPT" if args.prefix_smoke
                   else "Verify scheduling and backend build entry points")
        write_json(run / "meta.json", build_meta(
            run_id=run.name, stage="M" if args.prefix_smoke else "K–M", purpose=purpose,
            started_at=started, finished_at=finished, workdir=str(SIM), environment=collect_environment(),
            commands=commands, source_identity={"git_head": manifest["git_head"], "sha256": digest},
            inputs=hash_files(run, sorted((run / "inputs").rglob("*.json"))),
            seed=29, wall_clock_s=(finished - started).total_seconds(),
            extra={"runner_argv": [sys.executable, *sys.argv], "status": summary["status"]},
        ))
        (run / "publication/figures").mkdir()
        unit = summary["unit"]
        unit_report = ("" if args.prefix_smoke else
                       f"- Unit tests {unit.get('passed', 0)}/{unit.get('executed', 0)} passed\n")
        smoke_report = ""
        if args.prefix_smoke:
            smoke_report = ("\n| Case | Requests | Output tokens | Simulated ns | P hit tokens | D hit tokens |\n"
                            "| --- | ---: | ---: | ---: | ---: | ---: |\n")
            for name, result in summary["cases"].items():
                if "failure" in result:
                    smoke_report += f"| {name} | Failed | | | | |\n"
                    continue
                cache = result["prefix_cache"]
                smoke_report += (
                    f"| {name} | {result['finished']} | {result['tokens']} | {result['simulated_time_ns']} "
                    f"| {cache['p_hit_tokens']} | {cache['d_hit_tokens']} |\n"
                )
        (run / "publication/report.md").write_text(
            f"# {purpose}\n\n"
            f"- Run `{run.name}`, status **{summary['status']}**\n"
            f"- Source `{manifest['git_head']}`, manifest SHA-256 `{digest}`\n"
            f"{unit_report}"
            f"- CLI cases {summary['passed']}/{summary['executed']} passed "
            f"({summary.get('planned', 0)} planned)\n"
            f"- Build directory `{builds}`\n"
            f"- [Summary](../summary.json), [command and environment records](../meta.json), "
            f"[logs](../logs/)\n"
            f"{smoke_report}",
            encoding="utf-8",
        )
    return int(summary["status"] != "passed")


if __name__ == "__main__":
    sys.exit(main())
