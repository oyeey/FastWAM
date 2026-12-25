"""Extract the first N frames of every episode in a FastWAM LeRobot dataset.

Default:
    src = data/tienyi/insert_chip_into_baseboard
    dst = data/tienyi/insert_chip_into_baseboard_test
    frames = 300

Parquet rows, videos, episode lengths, global indices, and stats are rewritten
so the output stays a valid LeRobot v2.1 dataset.

启动方式
python scripts/data_convert/extract_first_n_frames.py
python scripts/data_convert/extract_first_n_frames.py --frames 300 --num-workers 16 --overwrite
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import av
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

DEFAULT_SRC = ROOT / "data" / "tienyi" / "insert_chip_into_baseboard"
DEFAULT_DST = ROOT / "data" / "tienyi" / "insert_chip_into_baseboard_test"
DEFAULT_FRAMES = 300
DEFAULT_NUM_WORKERS = 16


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def video_keys(info: dict) -> list[str]:
    return [key for key, feature in info["features"].items() if feature.get("dtype") == "video"]


def episode_chunk(episode_index: int) -> int:
    return episode_index // DEFAULT_CHUNK_SIZE


def parquet_path(root: Path, episode_index: int) -> Path:
    return root / DEFAULT_PARQUET_PATH.format(
        episode_chunk=episode_chunk(episode_index),
        episode_index=episode_index,
    )


def video_path(root: Path, episode_index: int, video_key: str) -> Path:
    return root / DEFAULT_VIDEO_PATH.format(
        episode_chunk=episode_chunk(episode_index),
        video_key=video_key,
        episode_index=episode_index,
    )


def count_video_frames(path: Path) -> int:
    with av.open(str(path), "r") as container:
        stream = container.streams.video[0]
        if stream.frames:
            return int(stream.frames)
        return sum(1 for _ in container.decode(video=0))


def trim_video(src: Path, dst: Path, frames: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    copy_cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-frames:v",
        str(frames),
        "-c",
        "copy",
        str(dst),
    ]
    subprocess.run(copy_cmd, check=True)
    if count_video_frames(dst) == frames:
        return
    encode_cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-frames:v",
        str(frames),
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "30",
        "-g",
        "2",
        "-preset",
        "veryfast",
        str(dst),
    ]
    subprocess.run(encode_cmd, check=True)
    written = count_video_frames(dst)
    if written != frames:
        raise RuntimeError(f"{dst} has {written} frames, expected {frames}")


def slice_parquet(src: Path, dst: Path, frames: int, index_start: int) -> dict[str, np.ndarray]:
    table = pq.read_table(src)
    keep = min(frames, table.num_rows)
    if keep < 2:
        raise ValueError(f"{src} has only {keep} frames after truncation")
    table = table.slice(0, keep)
    index = pa.array(np.arange(index_start, index_start + keep, dtype=np.int64))
    arrays = [index if name == "index" else table[name] for name in table.column_names]
    sliced = pa.Table.from_arrays(arrays, names=table.column_names)
    if table.schema.metadata:
        sliced = sliced.replace_schema_metadata(table.schema.metadata)
    dst.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(sliced, dst)

    episode_data = {}
    for name in sliced.column_names:
        column = sliced[name]
        if pa.types.is_list(column.type) or pa.types.is_fixed_size_list(column.type):
            episode_data[name] = np.stack(column.to_pylist())
        else:
            episode_data[name] = np.asarray(column.to_pylist())
    return episode_data


def extract_episode_job(job: dict) -> dict:
    src = Path(job["src"])
    dst = Path(job["dst"])
    episode_index = int(job["episode_index"])
    frames = int(job["frames"])
    index_start = int(job["index_start"])
    keys = job["video_keys"]

    episode_data = slice_parquet(
        parquet_path(src, episode_index),
        parquet_path(dst, episode_index),
        frames,
        index_start,
    )
    length = len(episode_data["frame_index"])
    for key in keys:
        src_video = video_path(src, episode_index, key)
        dst_video = video_path(dst, episode_index, key)
        src_frames = count_video_frames(src_video)
        if src_frames < length:
            raise RuntimeError(
                f"{src_video} has {src_frames} frames, parquet has {length}"
            )
        trim_video(src_video, dst_video, length)

    stats = compute_episode_stats(
        episode_data, job["features"], is_compute_episode_stats_image=False
    )
    return {
        "episode_index": episode_index,
        "length": length,
        "stats": stats,
        "tasks": job["tasks"],
        "raw_file_name": job.get("raw_file_name"),
        "episode_id": job.get("episode_id"),
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC)
    parser.add_argument("--dst", type=Path, default=DEFAULT_DST)
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-episodes", type=int, default=None)
    args = parser.parse_args()
    if args.frames < 2:
        raise SystemExit("--frames must be >= 2")
    if args.num_workers < 1:
        raise SystemExit("--num-workers must be >= 1")
    if not (args.src / "meta" / "info.json").is_file():
        raise SystemExit(f"missing LeRobot dataset: {args.src}")

    info = json.loads((args.src / "meta" / "info.json").read_text())
    episodes = load_jsonl(args.src / "meta" / "episodes.jsonl")
    episodes.sort(key=lambda item: int(item["episode_index"]))
    if args.max_episodes is not None:
        episodes = episodes[: args.max_episodes]
    if not episodes:
        raise SystemExit("no episodes to extract")

    if args.dst.exists():
        if not args.overwrite:
            raise SystemExit(f"{args.dst} exists. Pass --overwrite to replace it.")
        shutil.rmtree(args.dst)
    (args.dst / "meta").mkdir(parents=True, exist_ok=True)

    keys = video_keys(info)
    jobs = []
    index_start = 0
    for episode in episodes:
        episode_index = int(episode["episode_index"])
        length = min(int(episode["length"]), args.frames)
        jobs.append(
            {
                "src": str(args.src),
                "dst": str(args.dst),
                "episode_index": episode_index,
                "frames": args.frames,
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
        f"extracting first {args.frames} frames from {len(jobs)} episodes: "
        f"{args.src} -> {args.dst}",
        flush=True,
    )
    results: list[dict | None] = [None] * len(jobs)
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

    tasks_src = args.src / "meta" / "tasks.jsonl"
    if tasks_src.is_file():
        shutil.copy2(tasks_src, args.dst / "meta" / "tasks.jsonl")

    total_frames = 0
    max_chunk = 0
    for episode, result in zip(episodes, results, strict=True):
        if result is None:
            raise RuntimeError("missing extraction result")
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
        max_chunk = max(max_chunk, result["episode_index"] // DEFAULT_CHUNK_SIZE)

    info["total_episodes"] = len(results)
    info["total_frames"] = total_frames
    info["total_videos"] = len(results) * len(keys)
    info["total_chunks"] = max_chunk + 1
    info["splits"] = {"train": f"0:{len(results)}"}
    first_video = video_path(args.dst, int(episodes[0]["episode_index"]), keys[0])
    video_info = get_video_info(first_video)
    for key in keys:
        info["features"][key]["info"] = video_info
    write_info(info, args.dst)

    conversion_meta_src = args.src / "meta" / "conversion_from_meta.json"
    if conversion_meta_src.is_file():
        payload = json.loads(conversion_meta_src.read_text())
        payload["source_dataset"] = str(args.src)
        payload["extract_frames"] = args.frames
        payload["converted"] = len(results)
        length_by_index = {result["episode_index"]: result["length"] for result in results}
        for item in payload.get("episodes") or []:
            episode_index = int(item["episode_index"])
            if episode_index in length_by_index:
                item["converted_frames"] = length_by_index[episode_index]
        (args.dst / "meta" / "conversion_from_meta.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        )

    parquet_files = list((args.dst / "data").rglob("*.parquet"))
    video_files = list((args.dst / "videos").rglob("*.mp4"))
    if len(parquet_files) != len(results):
        raise RuntimeError(f"expected {len(results)} parquet files, found {len(parquet_files)}")
    if len(video_files) != len(results) * len(keys):
        raise RuntimeError(
            f"expected {len(results) * len(keys)} videos, found {len(video_files)}"
        )
    print(
        f"done. episodes={len(results)} frames={total_frames} "
        f"videos={len(video_files)} dst={args.dst}",
        flush=True,
    )


if __name__ == "__main__":
    main()
