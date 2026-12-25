"""Convert HDF5 episodes listed in an OpenPI conversion_meta.json to FastWAM LeRobot.

Task paths live in `scripts/data_convert/task_filter.json`. Each task gives:

- `conversion_meta`: OpenPI meta file. `episodes` is the keep list;
  `excluded_episodes` is skipped.
- `h5_roots`: directories that contain the corresponding `trajectory.hdf5`.

HDF5 files are resolved under those roots:

1. rewrite dataset prefixes and `/raw_data/` <-> `/raw_data_all/`
2. look up the relative path under each H5 root
3. look up the `ep-*` directory name
4. optionally fall back to the original `source_hdf5` path

Output matches `convert_tienyi_h5_to_lerobot.py`: LeRobot v2.1 with 16-D
absolute EE state, 20-D rotation-6D action, and full 480x640 videos. Camera
crops stay in `image_crop.json` and are applied when loading train/val samples.
If the matching OpenPI LeRobot dataset has `action_quality`, that per-frame
label is copied into the converted parquet.

启动方式
python scripts/data_convert/convert_from_conversion_meta.py --task insert_chip_into_baseboard --dry-run
python scripts/data_convert/convert_from_conversion_meta.py --task insert_chip_into_baseboard --num-workers 16
python scripts/data_convert/convert_from_conversion_meta.py --task insert_chip_into_baseboard --num-workers 16 --overwrite

If `--dst` already exists, conversion resumes unless `--overwrite` is passed.

运行日志默认写到 `logs/convert_<task>.log`，并同步打到终端，每行立即 flush。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from convert_tienyi_h5_to_lerobot import (  # noqa: E402
    CAMERAS,
    DEFAULT_NUM_WORKERS,
    FPS,
    _intern_tasks,
    _map_jobs,
    assert_resume_compatible,
    attach_action_quality,
    build_conversion_plan,
    collect_resume_results,
    convert_episode_job,
    existing_episode_indices,
    merge_convert_results,
    prepare_output_dataset,
    probe_episode,
    source_lerobot_has_action_quality,
    write_conversion_plan,
    write_dataset_meta,
)

TASK_FILTER_PATH = SCRIPT_DIR / "task_filter.json"
DEFAULT_LOG_DIR = ROOT / "logs"
DATASET_PREFIXES = (
    "/media/jushen/eai/rl/datasets/",
    "/media/eai-rl/datasets/",
)


class _TeeStream:
    """Write the same text to the terminal and a log file, flushing every chunk."""

    def __init__(self, primary, log_file):
        self.primary = primary
        self.log_file = log_file

    def write(self, data):
        self.primary.write(data)
        self.log_file.write(data)
        self.flush()
        return len(data)

    def flush(self):
        self.primary.flush()
        self.log_file.flush()

    def isatty(self):
        return self.primary.isatty()

    def fileno(self):
        return self.primary.fileno()

    @property
    def encoding(self):
        return getattr(self.primary, "encoding", "utf-8")

    def __getattr__(self, name):
        return getattr(self.primary, name)


def setup_logging(log_path: Path) -> Path:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", encoding="utf-8", buffering=1)
    sys.stdout = _TeeStream(sys.__stdout__, log_file)
    sys.stderr = _TeeStream(sys.__stderr__, log_file)
    if hasattr(sys.__stdout__, "reconfigure"):
        sys.__stdout__.reconfigure(line_buffering=True)
    if hasattr(sys.__stderr__, "reconfigure"):
        sys.__stderr__.reconfigure(line_buffering=True)
    return log_path


def load_task_filter(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"missing task filter: {path}")
    registry = json.loads(path.read_text())
    return {key: value for key, value in registry.items() if not key.startswith("_")}


def load_conversion_meta(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"missing conversion meta: {path}")
    meta = json.loads(path.read_text())
    episodes = meta.get("episodes") or {}
    if not episodes:
        raise SystemExit(f"{path} has no episodes")
    return meta


def kept_episodes(meta: dict) -> list[tuple[str, dict]]:
    excluded = set((meta.get("excluded_episodes") or {}).keys())
    items = []
    for episode_id, info in (meta.get("episodes") or {}).items():
        if episode_id in excluded:
            continue
        items.append((episode_id, info))
    items.sort(key=lambda item: (int(item[1].get("episode_index", 10**9)), item[0]))
    return items


def normalize_dataset_path(path_text: str) -> str:
    text = str(Path(path_text))
    for prefix in DATASET_PREFIXES:
        if text.startswith(prefix):
            return "/media/eai-rl/datasets/" + text[len(prefix) :]
    return text


def candidate_source_paths(source_hdf5: str) -> list[Path]:
    normalized = normalize_dataset_path(source_hdf5)
    variants = [normalized, str(Path(source_hdf5))]
    rewritten = []
    for text in variants:
        rewritten.append(text)
        rewritten.append(text.replace("/raw_data/", "/raw_data_all/"))
        rewritten.append(text.replace("/raw_data_all/", "/raw_data/"))
    candidates = []
    seen = set()
    for text in rewritten:
        if text in seen:
            continue
        seen.add(text)
        candidates.append(Path(text))
    return candidates


def _under_h5_roots(path: Path, h5_roots: list[Path]) -> bool:
    try:
        resolved = path.resolve()
    except FileNotFoundError:
        return False
    for root in h5_roots:
        try:
            resolved.relative_to(root.resolve())
            return True
        except (ValueError, FileNotFoundError):
            continue
    return False


def remap_source_path(source_hdf5: str, h5_roots: list[Path]) -> Path | None:
    """Find the episode under the requested H5 roots."""
    source_texts = [normalize_dataset_path(source_hdf5), str(Path(source_hdf5))]
    candidates: list[Path] = []
    for source_text in source_texts:
        candidates.extend(candidate_source_paths(source_text))
        for root in h5_roots:
            marker = f"/{root.name}/"
            if marker in source_text:
                candidates.append(root / source_text.split(marker, 1)[1])
    seen = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.is_file() and _under_h5_roots(candidate, h5_roots):
            return candidate
    return None


def index_h5_by_episode_id(h5_roots: list[Path]) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for root in h5_roots:
        if not root.is_dir():
            raise SystemExit(f"h5 root does not exist: {root}")
        for traj in root.rglob("trajectory.hdf5"):
            if traj.parent.name != "tienkung_hdf5":
                continue
            episode_id = traj.parent.parent.name
            if episode_id not in index:
                index[episode_id] = traj
    return index


def resolve_h5_path(
    episode_id: str,
    source_hdf5: str,
    h5_roots: list[Path],
    episode_index: dict[str, Path],
    fallback_source: bool,
) -> tuple[Path | None, str]:
    remapped = remap_source_path(source_hdf5, h5_roots)
    if remapped is not None:
        return remapped, "h5_root"
    indexed = episode_index.get(episode_id)
    if indexed is not None and indexed.is_file():
        return indexed, "episode_id"
    if fallback_source:
        original = Path(source_hdf5)
        if original.is_file():
            return original, "fallback_source"
        normalized = Path(normalize_dataset_path(source_hdf5))
        if normalized.is_file():
            return normalized, "fallback_source"
    return None, "missing"


def select_episodes(
    meta: dict,
    h5_roots: list[Path],
    fallback_source: bool,
) -> tuple[list[dict], list[dict]]:
    print(f"indexing hdf5 under {', '.join(str(root) for root in h5_roots)}")
    episode_index = index_h5_by_episode_id(h5_roots)
    print(f"indexed {len(episode_index)} hdf5 files")

    selected = []
    missing = []
    how_counts: dict[str, int] = {}
    for episode_id, info in kept_episodes(meta):
        source_hdf5 = info.get("source_hdf5")
        if not source_hdf5:
            missing.append({"episode_id": episode_id, "reason": "missing source_hdf5"})
            continue
        h5_path, how = resolve_h5_path(
            episode_id, source_hdf5, h5_roots, episode_index, fallback_source
        )
        how_counts[how] = how_counts.get(how, 0) + 1
        record = {
            "episode_id": episode_id,
            "source_hdf5": source_hdf5,
            "meta_episode_index": info.get("episode_index"),
            "meta_frames": info.get("frames"),
            "meta_frames_original": info.get("frames_original"),
            "resolve": how,
        }
        if h5_path is None:
            missing.append(record)
            continue
        record["h5_path"] = h5_path
        selected.append(record)
    print("resolve counts:", dict(sorted(how_counts.items())))
    return selected, missing


def write_selection_manifest(dst: Path, payload: dict) -> None:
    meta_dir = dst / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / "conversion_from_meta.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    )


def resolve_task_paths(args) -> tuple[str, Path, list[Path], str | None, Path | None]:
    registry = load_task_filter(args.task_filter)
    task_info = None
    task_name = args.task
    if task_name is not None:
        if task_name not in registry:
            available = ", ".join(sorted(registry))
            raise SystemExit(f"unknown task {task_name!r}. Available: {available}")
        task_info = registry[task_name]
    elif args.meta is None or not args.h5_root:
        available = ", ".join(sorted(registry))
        raise SystemExit(f"pass --task. Available: {available}")

    meta_path = args.meta
    if meta_path is None:
        meta_path = Path(task_info["conversion_meta"])
    h5_roots = list(args.h5_root) if args.h5_root else [Path(path) for path in task_info["h5_roots"]]
    if not h5_roots:
        raise SystemExit("no h5_roots configured")
    task_description = None if task_info is None else task_info.get("task_description")
    lerobot_dir = args.lerobot_dir
    if lerobot_dir is None and task_info is not None and task_info.get("lerobot_dir"):
        lerobot_dir = Path(task_info["lerobot_dir"])
    if lerobot_dir is None:
        lerobot_dir = meta_path.parent
    return task_name or "tienyi_from_meta", meta_path, h5_roots, task_description, lerobot_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        default=None,
        help="Task name in scripts/data_convert/task_filter.json.",
    )
    parser.add_argument(
        "--task-filter",
        type=Path,
        default=TASK_FILTER_PATH,
        help="Task registry with conversion_meta and h5_roots.",
    )
    parser.add_argument("--meta", type=Path, default=None, help="Override conversion_meta path.")
    parser.add_argument(
        "--lerobot-dir",
        type=Path,
        default=None,
        help="OpenPI LeRobot dataset used to copy action_quality. Defaults to conversion_meta parent.",
    )
    parser.add_argument(
        "--h5-root",
        type=Path,
        action="append",
        default=None,
        help="Override HDF5 task directories. Repeatable.",
    )
    parser.add_argument("--dst", type=Path, default=None)
    parser.add_argument("--repo-id", default=None)
    parser.add_argument(
        "--no-fallback-source",
        action="store_true",
        help="Do not fall back to conversion_meta.json source_hdf5 when H5 roots miss the file.",
    )
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="Convert resolved episodes even if some meta episodes have no HDF5.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Truncate each episode. Only for a pipeline smoke test.",
    )
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--vcodec", default="h264", choices=["h264", "hevc", "libsvtav1"])
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete --dst and convert from scratch. Without this flag, an existing --dst is resumed.",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="Log file path. Defaults to logs/convert_<task>.log.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
        help=f"Episode conversion processes. Defaults to {DEFAULT_NUM_WORKERS}.",
    )
    args = parser.parse_args()
    if args.num_workers < 1:
        raise SystemExit("--num-workers must be >= 1")

    cli_task, meta_path, h5_roots, filter_description, lerobot_dir = resolve_task_paths(args)
    meta = load_conversion_meta(meta_path)
    task_name = args.task or meta.get("task") or cli_task
    log_path = args.log or (DEFAULT_LOG_DIR / f"convert_{task_name}.log")
    setup_logging(log_path)
    print(f"logging to {log_path}")
    task_description = meta.get("task_description") or filter_description
    if not task_description:
        raise SystemExit(f"{meta_path} is missing task_description")
    if args.dst is None:
        args.dst = ROOT / "data" / "tienyi" / task_name
    if args.repo_id is None:
        args.repo_id = task_name

    unique_roots = []
    seen_roots = set()
    for root in h5_roots:
        key = str(root.resolve()) if root.exists() else str(root)
        if key in seen_roots:
            continue
        seen_roots.add(key)
        unique_roots.append(root)

    kept = kept_episodes(meta)
    excluded_n = len(meta.get("excluded_episodes") or {})
    print(
        f"task={task_name} meta={meta_path}: keep={len(kept)} excluded={excluded_n}"
    )
    selected, missing = select_episodes(
        meta, unique_roots, fallback_source=not args.no_fallback_source
    )
    print(f"resolved {len(selected)} / {len(kept)}; missing {len(missing)}")
    if missing:
        preview = ", ".join(item["episode_id"] for item in missing[:5])
        print(f"missing examples: {preview}")
        if not args.skip_missing:
            raise SystemExit(
                f"{len(missing)} episodes from {meta_path} have no HDF5. "
                "Pass --skip-missing to convert the resolved subset."
            )

    if args.max_episodes is not None:
        selected = selected[: args.max_episodes]
    if not selected:
        raise SystemExit("no episodes to convert")

    if args.dry_run:
        action = "resume" if args.dst.exists() and not args.overwrite else "convert"
        print(f"dry-run: would {action} {len(selected)} episodes -> {args.dst}")
        print(f"first: {selected[0]['episode_id']} {selected[0]['h5_path']}")
        print(f"last:  {selected[-1]['episode_id']} {selected[-1]['h5_path']}")
        return

    print(f"converting {len(selected)} episodes -> {args.dst} with {args.num_workers} workers")
    include_action_quality = source_lerobot_has_action_quality(lerobot_dir)
    if include_action_quality:
        print(f"copying action_quality from {lerobot_dir}")
    else:
        print(f"{lerobot_dir} has no action_quality; skip that field")

    probe_jobs = [
        {
            "h5_path": str(episode["h5_path"]),
            "episode_id": episode["episode_id"],
            "max_frames": args.max_frames,
            "task_description": task_description,
        }
        for episode in selected
    ]
    print(f"probing {len(probe_jobs)} episodes")
    probes = _map_jobs(probe_jobs, args.num_workers, probe_episode, "probed")
    task_to_index = _intern_tasks(probes)

    index_start = 0
    convert_jobs = []
    encoder_threads = 1 if args.num_workers > 1 else max(1, (os.cpu_count() or 1) // 4)
    for episode_index, (episode, probe) in enumerate(zip(selected, probes, strict=True)):
        convert_jobs.append(
            {
                "h5_path": probe["h5_path"],
                "episode_id": probe["episode_id"],
                "dst": str(args.dst),
                "episode_index": episode_index,
                "index_start": index_start,
                "n": probe["n"],
                "fps": args.fps,
                "max_frames": args.max_frames,
                "task_description": task_description,
                "task_to_index": task_to_index,
                "vcodec": args.vcodec,
                "encoder_threads": encoder_threads,
            }
        )
        if include_action_quality:
            source_episode_index = episode.get("meta_episode_index")
            if source_episode_index is None:
                raise SystemExit(f"{episode['episode_id']} is missing episode_index in {meta_path}")
            attach_action_quality(convert_jobs[-1], lerobot_dir, int(source_episode_index))
        index_start += probe["n"]

    plan = build_conversion_plan(
        convert_jobs, args.fps, args.max_frames, include_action_quality
    )
    dataset_meta, resumed = prepare_output_dataset(
        args.dst,
        args.repo_id,
        args.fps,
        args.overwrite,
        include_action_quality,
    )
    if resumed:
        extra = sorted(index for index in existing_episode_indices(args.dst) if index >= len(convert_jobs))
        if extra:
            raise SystemExit(
                f"{args.dst} has episode files beyond the current list, e.g. {extra[0]}. "
                "Pass --overwrite to rebuild."
            )
        assert_resume_compatible(args.dst, plan)
    write_conversion_plan(args.dst, plan)

    pending_jobs = convert_jobs
    if resumed:
        results, pending_jobs = collect_resume_results(
            args.dst, convert_jobs, probes, args.num_workers
        )
    else:
        results = [None] * len(convert_jobs)

    if pending_jobs:
        print(f"writing {len(pending_jobs)} episodes")
        pending_results = _map_jobs(pending_jobs, args.num_workers, convert_episode_job, "saved")
        results = merge_convert_results(results, pending_jobs, pending_results)
    else:
        print("all episodes already converted; rewriting meta")
        results = merge_convert_results(results, [], [])
    write_dataset_meta(
        dst=args.dst,
        meta=dataset_meta,
        probes=probes,
        results=results,
        task_to_index=task_to_index,
    )
    write_selection_manifest(
        args.dst,
        {
            "source_meta": str(meta_path),
            "h5_roots": [str(root) for root in unique_roots],
            "task": task_name,
            "task_description": task_description,
            "kept_in_meta": len(kept),
            "excluded_in_meta": excluded_n,
            "converted": len(results),
            "missing": [
                {
                    "episode_id": item["episode_id"],
                    "source_hdf5": item.get("source_hdf5"),
                }
                for item in missing
            ],
            "episodes": [
                {
                    "episode_index": index,
                    "episode_id": episode["episode_id"],
                    "h5_path": str(episode["h5_path"]),
                    "source_hdf5": episode["source_hdf5"],
                    "resolve": episode["resolve"],
                    "meta_frames": episode.get("meta_frames"),
                    "converted_frames": result["length"],
                }
                for index, (episode, result) in enumerate(zip(selected, results, strict=True))
            ],
        },
    )

    info = json.loads((args.dst / "meta" / "info.json").read_text())
    print(
        f"done. episodes={info['total_episodes']} frames={info['total_frames']} "
        f"codebase_version={info['codebase_version']} written={len(results)} "
        f"cameras={len(CAMERAS)}"
    )


if __name__ == "__main__":
    main()
