"""Drop LeRobot episodes that contain any action_quality == -1 frame.

Input is a FastWAM LeRobot v2.1 dataset such as:

    data/tienyi/assemble_bearings

If any frame in an episode has `action_quality == -1`, the whole episode is
removed. Kept episodes are rewritten with contiguous episode_index / global
index, copied videos, and updated meta so the output stays a valid dataset.

启动方式
python scripts/data_convert/filter_invalid_action_quality.py --dry-run
python scripts/data_convert/filter_invalid_action_quality.py \
    --src data/tienyi/assemble_bearings \
    --dst data/tienyi/assemble_bearings_no_invalid_quality \
    --num-workers 16 --overwrite
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fastwam.datasets.lerobot.lerobot.datasets.compute_stats import compute_episode_stats  # noqa: E402
from fastwam.datasets.lerobot.lerobot.datasets.utils import (  # noqa: E402
    DEFAULT_CHUNK_SIZE,
    DEFAULT_PARQUET_PATH,
    DEFAULT_VIDEO_PATH,
    write_episode,
    write_episode_stats,
    write_info,
)
from fastwam.datasets.lerobot.lerobot.datasets.video_utils import get_video_info  # noqa: E402

DEFAULT_SRC = ROOT / "data" / "tienyi" / "assemble_bearings"
DEFAULT_DST = ROOT / "data" / "tienyi" / "assemble_bearings_no_invalid_quality"
DEFAULT_NUM_WORKERS = 16
ACTION_QUALITY_KEY = "action_quality"
INVALID_QUALITY = -1


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def video_keys(info: dict) -> list[str]:
    return [key for key, feature in info["features"].items() if feature.get("dtype") == "video"]


def episode_chunk(episode_index: int, chunks_size: int = DEFAULT_CHUNK_SIZE) -> int:
    return episode_index // max(int(chunks_size), 1)


def parquet_path(root: Path, episode_index: int, chunks_size: int = DEFAULT_CHUNK_SIZE) -> Path:
    return root / DEFAULT_PARQUET_PATH.format(
        episode_chunk=episode_chunk(episode_index, chunks_size),
        episode_index=episode_index,
    )


def video_path(
    root: Path,
    episode_index: int,
    video_key: str,
    chunks_size: int = DEFAULT_CHUNK_SIZE,
) -> Path:
    return root / DEFAULT_VIDEO_PATH.format(
        episode_chunk=episode_chunk(episode_index, chunks_size),
        video_key=video_key,
        episode_index=episode_index,
    )


def scan_episode_quality(job: dict) -> dict:
    src = Path(job["src"])
    episode_index = int(job["episode_index"])
    chunks_size = int(job["chunks_size"])
    path = parquet_path(src, episode_index, chunks_size)
    if not path.is_file():
        raise FileNotFoundError(f"missing parquet: {path}")
    schema_names = pq.read_schema(path).names
    if ACTION_QUALITY_KEY not in schema_names:
        raise KeyError(f"{path} has no `{ACTION_QUALITY_KEY}` column")
    quality = np.asarray(
        pq.read_table(path, columns=[ACTION_QUALITY_KEY]).column(ACTION_QUALITY_KEY).to_pylist(),
        dtype=np.int64,
    ).reshape(-1)
    invalid = int((quality == INVALID_QUALITY).sum())
    return {
        "episode_index": episode_index,
        "length": int(quality.shape[0]),
        "invalid_frames": invalid,
        "keep": invalid == 0,
    }


def table_to_numpy(table: pa.Table) -> dict[str, np.ndarray]:
    episode_data = {}
    for name in table.column_names:
        column = table[name]
        if pa.types.is_list(column.type) or pa.types.is_fixed_size_list(column.type):
            episode_data[name] = np.stack(column.to_pylist())
        else:
            episode_data[name] = np.asarray(column.to_pylist())
    return episode_data


def rewrite_episode_job(job: dict) -> dict:
    src = Path(job["src"])
    dst = Path(job["dst"])
    old_index = int(job["old_index"])
    new_index = int(job["new_index"])
    index_start = int(job["index_start"])
    chunks_size = int(job["chunks_size"])
    keys = job["video_keys"]

    src_parquet = parquet_path(src, old_index, chunks_size)
    table = pq.read_table(src_parquet)
    length = table.num_rows
    if length != int(job["length"]):
        raise ValueError(
            f"episode {old_index} length mismatch: scan={job['length']} parquet={length}"
        )

    table = table.set_column(
        table.schema.get_field_index("episode_index"),
        "episode_index",
        pa.array([new_index] * length, type=table.schema.field("episode_index").type),
    )
    table = table.set_column(
        table.schema.get_field_index("index"),
        "index",
        pa.array(range(index_start, index_start + length), type=table.schema.field("index").type),
    )

    dst_parquet = parquet_path(dst, new_index, chunks_size)
    dst_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, dst_parquet)

    for key in keys:
        src_video = video_path(src, old_index, key, chunks_size)
        dst_video = video_path(dst, new_index, key, chunks_size)
        if not src_video.is_file():
            raise FileNotFoundError(f"missing video: {src_video}")
        dst_video.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_video, dst_video)

    stats = compute_episode_stats(
        table_to_numpy(table), job["features"], is_compute_episode_stats_image=False
    )
    return {
        "old_index": old_index,
        "episode_index": new_index,
        "length": length,
        "stats": stats,
        "tasks": job["tasks"],
        "raw_file_name": job.get("raw_file_name"),
        "episode_id": job.get("episode_id"),
    }


def run_jobs(jobs: list[dict], worker, num_workers: int, label: str) -> list[dict]:
    results: list[dict | None] = [None] * len(jobs)
    if not jobs:
        return []
    if num_workers == 1 or len(jobs) == 1:
        for index, job in enumerate(jobs):
            results[index] = worker(job)
            print(f"[{index + 1}/{len(jobs)}] {label}", flush=True)
        return results  # type: ignore[return-value]

    workers = min(num_workers, len(jobs))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        future_to_index = {executor.submit(worker, job): idx for idx, job in enumerate(jobs)}
        done = 0
        try:
            for future in as_completed(future_to_index):
                idx = future_to_index[future]
                results[idx] = future.result()
                done += 1
                print(f"[{done}/{len(jobs)}] {label}", flush=True)
        except Exception:
            for future in future_to_index:
                future.cancel()
            raise
    if any(item is None for item in results):
        raise RuntimeError(f"missing {label} result")
    return results  # type: ignore[return-value]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC)
    parser.add_argument("--dst", type=Path, default=DEFAULT_DST)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only scan and print which episodes would be dropped.",
    )
    args = parser.parse_args()

    if args.num_workers < 1:
        raise SystemExit("--num-workers must be >= 1")
    if not (args.src / "meta" / "info.json").is_file():
        raise SystemExit(f"missing LeRobot dataset: {args.src}")

    info = json.loads((args.src / "meta" / "info.json").read_text())
    if ACTION_QUALITY_KEY not in (info.get("features") or {}):
        raise SystemExit(f"{args.src} has no `{ACTION_QUALITY_KEY}` feature")

    chunks_size = int(info.get("chunks_size") or DEFAULT_CHUNK_SIZE)
    episodes = load_jsonl(args.src / "meta" / "episodes.jsonl")
    episodes.sort(key=lambda item: int(item["episode_index"]))
    if not episodes:
        raise SystemExit("no episodes to filter")

    scan_jobs = [
        {
            "src": str(args.src),
            "episode_index": int(episode["episode_index"]),
            "chunks_size": chunks_size,
        }
        for episode in episodes
    ]
    print(f"scanning {len(scan_jobs)} episodes in {args.src}", flush=True)
    scans = run_jobs(scan_jobs, scan_episode_quality, args.num_workers, "scanned episode")
    scan_by_index = {int(item["episode_index"]): item for item in scans}

    kept = []
    dropped = []
    for episode in episodes:
        episode_index = int(episode["episode_index"])
        scan = scan_by_index[episode_index]
        if scan["length"] != int(episode["length"]):
            raise ValueError(
                f"episode {episode_index} length mismatch: "
                f"meta={episode['length']} parquet={scan['length']}"
            )
        if scan["keep"]:
            kept.append(episode)
        else:
            dropped.append(
                {
                    "episode_index": episode_index,
                    "episode_id": episode.get("episode_id"),
                    "length": scan["length"],
                    "invalid_frames": scan["invalid_frames"],
                }
            )

    kept_frames = sum(int(episode["length"]) for episode in kept)
    dropped_frames = sum(item["length"] for item in dropped)
    print(
        f"keep={len(kept)} drop={len(dropped)} "
        f"keep_frames={kept_frames} drop_frames={dropped_frames}",
        flush=True,
    )
    if dropped:
        preview = ", ".join(
            f"{item['episode_index']}(-1:{item['invalid_frames']})" for item in dropped[:20]
        )
        more = "" if len(dropped) <= 20 else f" ... (+{len(dropped) - 20})"
        print(f"dropped episodes: {preview}{more}", flush=True)

    if args.dry_run:
        print("dry-run: no dataset written", flush=True)
        return

    if not kept:
        raise SystemExit("all episodes contain action_quality=-1; nothing to write")
    if args.src.resolve() == args.dst.resolve():
        raise SystemExit("--src and --dst must be different directories")
    if args.dst.exists():
        if not args.overwrite:
            raise SystemExit(f"{args.dst} exists. Pass --overwrite to replace it.")
        shutil.rmtree(args.dst)
    (args.dst / "meta").mkdir(parents=True, exist_ok=True)

    keys = video_keys(info)
    jobs = []
    index_start = 0
    for new_index, episode in enumerate(kept):
        jobs.append(
            {
                "src": str(args.src),
                "dst": str(args.dst),
                "old_index": int(episode["episode_index"]),
                "new_index": new_index,
                "index_start": index_start,
                "length": int(episode["length"]),
                "chunks_size": chunks_size,
                "video_keys": keys,
                "features": info["features"],
                "tasks": episode.get("tasks") or [],
                "raw_file_name": episode.get("raw_file_name"),
                "episode_id": episode.get("episode_id"),
            }
        )
        index_start += int(episode["length"])

    print(f"writing {len(jobs)} episodes: {args.src} -> {args.dst}", flush=True)
    results = run_jobs(jobs, rewrite_episode_job, args.num_workers, "saved episode")

    tasks_src = args.src / "meta" / "tasks.jsonl"
    if tasks_src.is_file():
        shutil.copy2(tasks_src, args.dst / "meta" / "tasks.jsonl")

    total_frames = 0
    max_chunk = 0
    old_to_new = {}
    for result in results:
        write_episode(
            {
                "episode_index": result["episode_index"],
                "tasks": result["tasks"],
                "length": result["length"],
                "raw_file_name": result["raw_file_name"],
                "episode_id": result["episode_id"],
            },
            args.dst,
        )
        write_episode_stats(result["episode_index"], result["stats"], args.dst)
        total_frames += result["length"]
        max_chunk = max(max_chunk, result["episode_index"] // chunks_size)
        old_to_new[result["old_index"]] = result["episode_index"]

    info["total_episodes"] = len(results)
    info["total_frames"] = total_frames
    info["total_videos"] = len(results) * len(keys)
    info["total_chunks"] = max_chunk + 1 if results else 0
    info["splits"] = {"train": f"0:{len(results)}"}
    if keys:
        first_video = video_path(args.dst, 0, keys[0], chunks_size)
        video_info = get_video_info(first_video)
        for key in keys:
            info["features"][key]["info"] = video_info
    write_info(info, args.dst)

    conversion_meta_src = args.src / "meta" / "conversion_from_meta.json"
    if conversion_meta_src.is_file():
        payload = json.loads(conversion_meta_src.read_text())
        payload["source_dataset"] = str(args.src)
        payload["filter_invalid_action_quality"] = INVALID_QUALITY
        payload["converted"] = len(results)
        payload["dropped_episodes"] = dropped
        kept_ids = {episode.get("episode_id") for episode in kept}
        if isinstance(payload.get("episodes"), list):
            rewritten = []
            for item in payload["episodes"]:
                old_index = item.get("episode_index")
                episode_id = item.get("episode_id")
                if old_index is not None and int(old_index) in old_to_new:
                    item = dict(item)
                    item["episode_index"] = old_to_new[int(old_index)]
                    rewritten.append(item)
                elif episode_id in kept_ids:
                    rewritten.append(item)
            payload["episodes"] = rewritten
        (args.dst / "meta" / "conversion_from_meta.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        )

    report = {
        "src": str(args.src),
        "dst": str(args.dst),
        "invalid_quality": INVALID_QUALITY,
        "src_episodes": len(episodes),
        "kept_episodes": len(kept),
        "dropped_episodes": dropped,
        "kept_frames": kept_frames,
        "dropped_frames": dropped_frames,
    }
    (args.dst / "meta" / "filter_invalid_action_quality.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )

    parquet_files = list((args.dst / "data").rglob("*.parquet"))
    video_files = list((args.dst / "videos").rglob("*.mp4"))
    if len(parquet_files) != len(results):
        raise RuntimeError(f"expected {len(results)} parquet files, found {len(parquet_files)}")
    if keys and len(video_files) != len(results) * len(keys):
        raise RuntimeError(
            f"expected {len(results) * len(keys)} videos, found {len(video_files)}"
        )
    print(
        f"done. episodes={len(results)} frames={total_frames} "
        f"dropped={len(dropped)} dst={args.dst}",
        flush=True,
    )


if __name__ == "__main__":
    main()
