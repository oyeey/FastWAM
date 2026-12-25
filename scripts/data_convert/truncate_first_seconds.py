"""Keep the first N seconds of every episode in a FastWAM LeRobot dataset.

Default target:
    data/tienyi/assemble_bearings_subtask1_first20s
    seconds = 20  ->  fps * 20 frames

Parquet rows, videos, episode lengths, global indices, and stats are rewritten
so the result stays a valid LeRobot v2.1 dataset. The truncated dataset is
written to a sibling temporary directory first; after validation it replaces
the original dataset.

启动方式
python scripts/data_convert/truncate_first_seconds.py --overwrite
python scripts/data_convert/truncate_first_seconds.py \
    --dataset data/tienyi/press_fitting_the_head_cross_roller_bearing_subtask1_first15s \
    --seconds 15 --num-workers 16 --overwrite
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

from extract_first_n_frames import (  # noqa: E402
    count_video_frames,
    extract_episode_job,
    load_jsonl,
    parquet_path,
    video_keys,
    video_path,
)
from fastwam.datasets.lerobot.lerobot.datasets.utils import (  # noqa: E402
    DEFAULT_CHUNK_SIZE,
    write_episode,
    write_episode_stats,
    write_info,
)
from fastwam.datasets.lerobot.lerobot.datasets.video_utils import get_video_info  # noqa: E402

DEFAULT_DATASET = ROOT / "data" / "tienyi" / "assemble_bearings_subtask1_first20s"
DEFAULT_SECONDS = 20.0
DEFAULT_NUM_WORKERS = 16


def tmp_dir_for(dataset: Path) -> Path:
    return dataset.parent / f".{dataset.name}.truncating"


def backup_dir_for(dataset: Path) -> Path:
    return dataset.parent / f".{dataset.name}.truncate_bak"


def update_conversion_meta(src_meta: Path, dst_meta: Path, seconds: float, frames: int, lengths: dict[int, int]) -> None:
    conversion_from_meta = src_meta / "conversion_from_meta.json"
    if conversion_from_meta.is_file():
        payload = json.loads(conversion_from_meta.read_text())
        payload["truncate_seconds"] = seconds
        payload["truncate_frames"] = frames
        payload["converted"] = len(lengths)
        for item in payload.get("episodes") or []:
            episode_index = int(item["episode_index"])
            if episode_index in lengths:
                item["converted_frames"] = lengths[episode_index]
        (dst_meta / "conversion_from_meta.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        )

    conversion_plan = src_meta / "conversion_plan.json"
    if conversion_plan.is_file():
        payload = json.loads(conversion_plan.read_text())
        payload["truncate_seconds"] = seconds
        payload["truncate_frames"] = frames
        index_start = 0
        for item in payload.get("episodes") or []:
            episode_index = int(item["episode_index"])
            if episode_index not in lengths:
                continue
            item["n"] = lengths[episode_index]
            item["index_start"] = index_start
            index_start += lengths[episode_index]
        (dst_meta / "conversion_plan.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        )


def replace_dataset(dataset: Path, tmp_dir: Path) -> None:
    backup_dir = backup_dir_for(dataset)
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    dataset.rename(backup_dir)
    try:
        tmp_dir.rename(dataset)
    except Exception:
        if not dataset.exists() and backup_dir.exists():
            backup_dir.rename(dataset)
        raise
    shutil.rmtree(backup_dir)


def validate_truncated_dataset(dataset: Path, expected_episodes: int, max_frames: int, keys: list[str]) -> None:
    info = json.loads((dataset / "meta" / "info.json").read_text())
    episodes = load_jsonl(dataset / "meta" / "episodes.jsonl")
    if info["total_episodes"] != expected_episodes or len(episodes) != expected_episodes:
        raise RuntimeError("truncated episode count mismatch")
    parquet_files = list((dataset / "data").rglob("*.parquet"))
    video_files = list((dataset / "videos").rglob("*.mp4"))
    if len(parquet_files) != expected_episodes:
        raise RuntimeError(f"expected {expected_episodes} parquet files, found {len(parquet_files)}")
    if len(video_files) != expected_episodes * len(keys):
        raise RuntimeError(
            f"expected {expected_episodes * len(keys)} videos, found {len(video_files)}"
        )
    total_frames = 0
    for episode in episodes:
        episode_index = int(episode["episode_index"])
        length = int(episode["length"])
        if length < 2 or length > max_frames:
            raise RuntimeError(f"episode {episode_index} has invalid truncated length {length}")
        total_frames += length
        parquet = parquet_path(dataset, episode_index)
        if not parquet.is_file():
            raise RuntimeError(f"missing parquet: {parquet}")
        for key in keys:
            video = video_path(dataset, episode_index, key)
            frames = count_video_frames(video)
            if frames != length:
                raise RuntimeError(f"{video} has {frames} frames, expected {length}")
    if info["total_frames"] != total_frames:
        raise RuntimeError(
            f"info.total_frames={info['total_frames']} does not match episode lengths {total_frames}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--seconds", type=float, default=DEFAULT_SECONDS)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-episodes", type=int, default=None)
    args = parser.parse_args()

    dataset = args.dataset if args.dataset.is_absolute() else (ROOT / args.dataset)
    if args.seconds <= 0:
        raise SystemExit("--seconds must be > 0")
    if args.num_workers < 1:
        raise SystemExit("--num-workers must be >= 1")
    if not args.overwrite:
        raise SystemExit("refusing to overwrite dataset without --overwrite")
    if not (dataset / "meta" / "info.json").is_file():
        raise SystemExit(f"missing LeRobot dataset: {dataset}")

    info = json.loads((dataset / "meta" / "info.json").read_text())
    fps = float(info["fps"])
    frames = int(round(args.seconds * fps))
    if frames < 2:
        raise SystemExit(f"{args.seconds}s at {fps} fps is only {frames} frames")

    episodes = load_jsonl(dataset / "meta" / "episodes.jsonl")
    episodes.sort(key=lambda item: int(item["episode_index"]))
    if args.max_episodes is not None:
        episodes = episodes[: args.max_episodes]
    if not episodes:
        raise SystemExit("no episodes to truncate")

    tmp_dir = tmp_dir_for(dataset)
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    (tmp_dir / "meta").mkdir(parents=True, exist_ok=True)

    keys = video_keys(info)
    jobs = []
    index_start = 0
    for episode in episodes:
        episode_index = int(episode["episode_index"])
        length = min(int(episode["length"]), frames)
        jobs.append(
            {
                "src": str(dataset),
                "dst": str(tmp_dir),
                "episode_index": episode_index,
                "frames": frames,
                "index_start": index_start,
                "video_keys": keys,
                "features": info["features"],
                "tasks": episode.get("tasks") or [],
                "raw_file_name": episode.get("raw_file_name"),
                "episode_id": episode.get("episode_id"),
            }
        )
        index_start += length

    print(
        f"truncating {dataset} to first {args.seconds:g}s "
        f"({frames} frames at {fps:g} fps), episodes={len(jobs)}",
        flush=True,
    )
    results: list[dict | None] = [None] * len(jobs)
    try:
        if args.num_workers == 1 or len(jobs) == 1:
            for index, job in enumerate(jobs):
                results[index] = extract_episode_job(job)
                print(
                    f"[{index + 1}/{len(jobs)}] saved episode_{job['episode_index']:06d}",
                    flush=True,
                )
        else:
            workers = min(args.num_workers, len(jobs))
            with ProcessPoolExecutor(max_workers=workers) as executor:
                future_to_index = {
                    executor.submit(extract_episode_job, job): idx for idx, job in enumerate(jobs)
                }
                done = 0
                try:
                    for future in as_completed(future_to_index):
                        idx = future_to_index[future]
                        results[idx] = future.result()
                        done += 1
                        print(
                            f"[{done}/{len(jobs)}] saved episode_{jobs[idx]['episode_index']:06d}",
                            flush=True,
                        )
                except Exception:
                    for future in future_to_index:
                        future.cancel()
                    raise

        tasks_src = dataset / "meta" / "tasks.jsonl"
        if tasks_src.is_file():
            shutil.copy2(tasks_src, tmp_dir / "meta" / "tasks.jsonl")

        total_frames = 0
        max_chunk = 0
        lengths: dict[int, int] = {}
        for result in results:
            if result is None:
                raise RuntimeError("missing truncation result")
            write_episode(
                {
                    "episode_index": result["episode_index"],
                    "tasks": result["tasks"],
                    "length": result["length"],
                    "raw_file_name": result["raw_file_name"],
                    "episode_id": result["episode_id"],
                },
                tmp_dir,
            )
            write_episode_stats(result["episode_index"], result["stats"], tmp_dir)
            lengths[int(result["episode_index"])] = int(result["length"])
            total_frames += result["length"]
            max_chunk = max(max_chunk, result["episode_index"] // DEFAULT_CHUNK_SIZE)

        info["total_episodes"] = len(results)
        info["total_frames"] = total_frames
        info["total_videos"] = len(results) * len(keys)
        info["total_chunks"] = max_chunk + 1
        info["splits"] = {"train": f"0:{len(results)}"}
        first_video = video_path(tmp_dir, int(episodes[0]["episode_index"]), keys[0])
        video_info = get_video_info(first_video)
        for key in keys:
            info["features"][key]["info"] = video_info
        write_info(info, tmp_dir)
        update_conversion_meta(dataset / "meta", tmp_dir / "meta", args.seconds, frames, lengths)
        validate_truncated_dataset(tmp_dir, len(results), frames, keys)
        replace_dataset(dataset, tmp_dir)
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        raise

    print(
        f"done. overwritten {dataset} episodes={len(results)} frames={total_frames} "
        f"videos={len(results) * len(keys)} max_frames={frames}",
        flush=True,
    )


if __name__ == "__main__":
    main()
