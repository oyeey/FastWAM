"""Scan task.json and write per-task episode stats, including qc labels.

For each task, walk every `trajectory.hdf5` under the configured data sources
and record:
- source name and path relative to that source
- whether the episode is a fail clip (`_fail` in the path)
- qc value from the nearest ancestor `qc.json` (`episodeId` -> `qcStatus`),
  or 0 if unlabeled

`task.json` may use `data_sources` with per-source `data_dir` and
`excluded_folders`, or the older task-level `data_dir` / `excluded_folders`.
Episodes whose relative path hits an excluded folder are omitted from the
episode list and counted in `excluded_summary`.

Results go to `scripts/data_convert/data_stats/<task>.yaml`. Re-running
updates existing files and drops episodes that are no longer on disk.

Usage:
    python scripts/data_convert/scan_data_stats.py
    python scripts/data_convert/scan_data_stats.py --task install_handle
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import sys
from pathlib import Path

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_TASK_JSON = SCRIPT_DIR / "task.json"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "data_stats"
DEFAULT_SOURCE = "default"


def load_task_registry(path: Path = DEFAULT_TASK_JSON) -> dict:
    registry = json.loads(path.read_text())
    return {k: v for k, v in registry.items() if not k.startswith("_")}


def normalize_data_sources(task_info: dict) -> dict[str, dict]:
    if "data_sources" not in task_info:
        return {
            DEFAULT_SOURCE: {
                "data_dir": str(task_info["data_dir"]),
                "excluded_folders": sorted(task_info.get("excluded_folders") or []),
            }
        }
    if "data_dir" in task_info or "excluded_folders" in task_info:
        raise ValueError("data_sources cannot be combined with task-level data_dir/excluded_folders")
    raw_sources = task_info["data_sources"]
    if not isinstance(raw_sources, dict) or not raw_sources:
        raise ValueError("data_sources must be a non-empty {name: {data_dir, excluded_folders}} mapping")
    sources = {}
    data_dirs = {}
    for name, source in raw_sources.items():
        if not isinstance(name, str) or not name:
            raise ValueError("data_sources names must be non-empty strings")
        if not isinstance(source, dict) or not source.get("data_dir"):
            raise ValueError(f"data source {name!r} is missing data_dir")
        data_dir = str(source["data_dir"])
        resolved_dir = Path(data_dir).expanduser().resolve()
        if resolved_dir in data_dirs:
            raise ValueError(
                f"data source {name!r} and {data_dirs[resolved_dir]!r} share data_dir {data_dir}"
            )
        data_dirs[resolved_dir] = name
        sources[name] = {
            "data_dir": data_dir,
            "excluded_folders": sorted(source.get("excluded_folders") or []),
        }
    return sources


def resolve_episode_source(
    sources: dict[str, dict], episode_info: dict, episode_id: str
) -> tuple[str, dict]:
    source_name = episode_info.get("source")
    if source_name is None:
        if len(sources) != 1:
            raise ValueError(f"episode {episode_id!r} is missing source; rerun scan_data_stats.py")
        source_name = next(iter(sources))
    if source_name not in sources:
        raise ValueError(
            f"episode {episode_id!r} refers to unknown source {source_name!r}; rerun scan_data_stats.py"
        )
    return source_name, sources[source_name]


def load_qc_index(qc_path: Path, cache: dict[Path, dict]) -> dict:
    """Load qc.json into episodeId -> qcStatus, with a path cache."""
    if qc_path not in cache:
        try:
            entries = json.loads(qc_path.read_text())
            cache[qc_path] = {entry["episodeId"]: int(entry["qcStatus"]) for entry in entries}
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            print(f"  [warn] failed to parse {qc_path}: {exc}", file=sys.stderr)
            cache[qc_path] = {}
    return cache[qc_path]


def find_qc_status(episode_dir: Path, task_dir: Path, cache: dict[Path, dict]) -> int:
    """Walk up from the episode dir to the nearest qc.json. Missing labels are 0."""
    current = episode_dir
    while True:
        qc_path = current / "qc.json"
        if qc_path.is_file():
            return load_qc_index(qc_path, cache).get(episode_dir.name, 0)
        if current == task_dir or current.parent == current:
            return 0
        current = current.parent


def scan_task(task_name: str, task_info: dict, output_dir: Path) -> Path:
    sources = normalize_data_sources(task_info)
    uses_data_sources = "data_sources" in task_info
    qc_cache: dict[Path, dict] = {}

    scanned: dict[str, dict] = {}
    excluded_hits: dict[str, dict[str, list[tuple[bool, int]]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    num_total = 0
    for source_name, source in sources.items():
        task_dir = Path(source["data_dir"])
        excluded_set = set(source["excluded_folders"])
        for traj_file in sorted(task_dir.rglob("trajectory.hdf5")):
            if traj_file.parent.name != "tienkung_hdf5":
                continue
            episode_dir = traj_file.parent.parent
            rel_parts = episode_dir.relative_to(task_dir).parts
            fail = any(part.endswith("_fail") for part in rel_parts)
            hit = next((part for part in rel_parts if part in excluded_set), None)
            qc = find_qc_status(episode_dir, task_dir, qc_cache)
            if hit is not None:
                excluded_hits[source_name][hit].append((fail, qc))
                continue
            episode_id = episode_dir.name
            if uses_data_sources and episode_id in scanned and scanned[episode_id]["source"] != source_name:
                previous = scanned[episode_id]
                raise ValueError(
                    f"{task_name}: episode_id {episode_id!r} appears in both "
                    f"{previous['source']!r} and {source_name!r}"
                )
            num_total += 1
            episode_info = {}
            if uses_data_sources:
                episode_info["source"] = source_name
            episode_info.update(
                {
                    "path": Path(*rel_parts).as_posix(),
                    "fail": fail,
                    "qc": qc,
                }
            )
            scanned[episode_id] = episode_info
    if len(scanned) != num_total:
        print(f"  [warn] {task_name}: duplicate episode_id, later entries overwrite earlier ones", file=sys.stderr)

    output_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = output_dir / f"{task_name}.yaml"
    existing: dict = {}
    if yaml_path.exists():
        existing = yaml.safe_load(yaml_path.read_text()) or {}

    episodes: dict[str, dict] = {}
    for key, val in (existing.get("episodes") or {}).items():
        episodes[val.get("episode_id", key)] = val
    removed = sorted(set(episodes) - set(scanned))
    for key in removed:
        del episodes[key]
    episodes.update(scanned)
    episodes = dict(sorted(episodes.items()))

    summary = {}
    for fail_flag, group_name in ((False, "success"), (True, "fail")):
        group = [episode["qc"] for episode in episodes.values() if episode["fail"] == fail_flag]
        summary[group_name] = {
            "total": len(group),
            "qc": dict(sorted(collections.Counter(group).items())),
        }

    excluded_summary = {}
    for source_name, source in sources.items():
        source_summary = {}
        for folder in source["excluded_folders"]:
            entries = excluded_hits[source_name].get(folder, [])
            source_summary[folder] = {
                "total": len(entries),
                "success": sum(1 for fail, _ in entries if not fail),
                "fail": sum(1 for fail, _ in entries if fail),
                "qc": dict(sorted(collections.Counter(qc for _, qc in entries).items())),
            }
        excluded_summary[source_name] = source_summary
    num_excluded = sum(
        stats["total"] for source_summary in excluded_summary.values() for stats in source_summary.values()
    )

    if uses_data_sources:
        source_config = {"data_sources": sources}
        output_excluded_summary = excluded_summary
    else:
        source = next(iter(sources.values()))
        source_config = {
            "data_dir": source["data_dir"],
            "excluded_folders": source["excluded_folders"],
        }
        output_excluded_summary = next(iter(excluded_summary.values()))

    doc = {
        "task": task_name,
        "task_description": task_info.get("task_description", ""),
        **source_config,
        "updated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "num_episodes": len(episodes),
        "summary": summary,
        "excluded_summary": output_excluded_summary,
        "episodes": episodes,
    }
    yaml_path.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False))

    print(
        f"[{task_name}] episodes={len(episodes)} "
        f"success={summary['success']['total']} qc={summary['success']['qc']} | "
        f"fail={summary['fail']['total']} qc={summary['fail']['qc']} | "
        f"removed={len(removed)} excluded={num_excluded} -> {yaml_path}"
    )
    for source_name, source_summary in excluded_summary.items():
        for folder, stats in source_summary.items():
            if stats["total"]:
                label = f"{source_name}/{folder}" if uses_data_sources else folder
                print(
                    f"    excluded {label}: {stats['total']} "
                    f"(success={stats['success']} fail={stats['fail']} qc={stats['qc']})"
                )
    return yaml_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default=None, help="Scan only this task. Default: all tasks in task.json.")
    parser.add_argument("--task-json", type=Path, default=DEFAULT_TASK_JSON)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    tasks = load_task_registry(args.task_json)
    if args.task is not None:
        if args.task not in tasks:
            available = ", ".join(sorted(tasks))
            raise SystemExit(f"unknown task {args.task!r}. Available: {available}")
        tasks = {args.task: tasks[args.task]}
    for task_name, task_info in tasks.items():
        scan_task(task_name, task_info, args.output_dir)


if __name__ == "__main__":
    main()
