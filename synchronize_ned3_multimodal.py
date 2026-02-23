#!/usr/bin/env python3
"""
Synchronize and combine image data with acoustic/heat flux data from the ned3-004 dataset.
Creates a unified mapping for machine learning pipelines.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd


def load_video_info(video_info_path: str) -> dict:
    """
    Parse videoInfo.txt to extract triggering time and frame rate.

    Returns:
        dict with keys: trigger_time_str, fps, time_zone
    """
    with open(video_info_path) as f:
        content = f.read()

    info = {}
    for line in content.strip().split("\n"):
        if line.startswith("Trigger time:"):
            info["trigger_time_str"] = line.split(":", 1)[1].strip()
        elif line.startswith("Sample Rate (fps):"):
            info["fps"] = int(re.search(r"\d+", line).group())
        elif line.startswith("Time Zone:"):
            info["time_zone"] = line.split(":", 1)[1].strip()

    if "fps" not in info:
        raise ValueError("Could not parse frame rate from videoInfo")
    if "trigger_time_str" not in info:
        raise ValueError("Could not parse trigger time from videoInfo")

    return info


def get_image_timestamps(images_dir: Path, fps: float) -> list[tuple[str, float]]:
    """
    Build list of (image_path, timestamp_seconds) for each frame.

    Frame 0 = time 0 (relative to trigger). Timestamps are in seconds from trigger.
    Supports both Boiling-32-NNNNN.tif and Frame_N naming patterns.
    """
    results = []
    for path in sorted(images_dir.iterdir()):
        if path.suffix.lower() not in (".tif", ".tiff", ".jpg", ".jpeg", ".png"):
            continue
        stem = path.stem
        # Match Boiling-32-00000 or Frame_0 style
        match = re.search(r"(\d+)$", stem)
        if match:
            frame_idx = int(match.group(1))
            t = frame_idx / fps
            results.append((str(path.resolve()), t))
    return results


def find_nearest_csv_row(
    csv_times: np.ndarray, target_time: float
) -> int:
    """Find index of CSV row with time nearest to target_time using searchsorted."""
    idx = np.searchsorted(csv_times, target_time, side="left")
    if idx == 0:
        return 0
    if idx >= len(csv_times):
        return len(csv_times) - 1
    if csv_times[idx] - target_time < target_time - csv_times[idx - 1]:
        return idx
    return idx - 1


def window_acoustic_data(
    df: pd.DataFrame,
    center_time: float,
    half_window_s: float,
) -> tuple[float, float]:
    """
    Aggregate sound and heat flux over a time window around center_time.
    Used when acoustic data has higher sampling rate than video.
    Returns (mean_sound, mean_heat_flux).
    """
    t = df["time"].values
    mask = (t >= center_time - half_window_s) & (t <= center_time + half_window_s)
    if not np.any(mask):
        # Fallback to nearest row
        idx = find_nearest_csv_row(t, center_time)
        return float(df.iloc[idx]["sound"]), float(df.iloc[idx]["heat flux"])
    subset = df.loc[mask]
    return float(subset["sound"].mean()), float(subset["heat flux"].mean())


def synchronize_multimodal(
    base_dir: str | Path,
    output_path: str | Path = "synchronized_multimodal_data.csv",
    use_windowing: bool = True,
) -> pd.DataFrame:
    """
    Synchronize images with CSV and create unified DataFrame.

    Args:
        base_dir: Path to ned3-004_BoilingAcousticsHydrophone directory
        output_path: Where to save the output CSV
        use_windowing: If True, use time-window aggregation when acoustic sampling
                       rate > video fps. If False, use nearest-neighbor only.

    Returns:
        DataFrame with columns: image_path, frame_idx, timestamp_s, sound, heat_flux
    """
    base_dir = Path(base_dir)
    video_info_path = base_dir / "videoInfo.txt"
    csv_path = base_dir / "sound_heat_flux.csv"
    images_dir = base_dir / "Boiling-32_Images"

    if not video_info_path.exists():
        raise FileNotFoundError(f"videoInfo not found: {video_info_path}")
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images dir not found: {images_dir}")

    # 1. Load metadata
    info = load_video_info(video_info_path)
    fps = info["fps"]
    trigger_time_str = info.get("trigger_time_str", "N/A")

    # 2. Build image timeline
    image_list = get_image_timestamps(images_dir, fps)
    if not image_list:
        raise ValueError(f"No valid images found in {images_dir}")

    # 3. Load CSV
    df_csv = pd.read_csv(csv_path)
    if "time" not in df_csv.columns or "sound" not in df_csv.columns:
        raise ValueError("CSV must have 'time' and 'sound' columns")
    # Heat flux is interpolated to acoustic time marks (README); use 'time' for sync
    df_csv["time"] = pd.to_numeric(df_csv["time"], errors="coerce")
    df_csv = df_csv.dropna(subset=["time"])
    csv_times = df_csv["time"].values

    # Window half-width: half of one frame period
    frame_period = 1.0 / fps
    half_window = frame_period / 2.0 if use_windowing else 0.0

    # 4. Data fusion
    rows = []
    for image_path, timestamp_s in image_list:
        frame_idx = int(round(timestamp_s * fps))
        if half_window > 0:
            sound_val, heat_val = window_acoustic_data(
                df_csv, timestamp_s, half_window
            )
        else:
            idx = find_nearest_csv_row(csv_times, timestamp_s)
            sound_val = float(df_csv.iloc[idx]["sound"])
            heat_val = float(df_csv.iloc[idx]["heat flux"])

        rows.append({
            "image_path": image_path,
            "frame_idx": frame_idx,
            "timestamp_s": timestamp_s,
            "sound": sound_val,
            "heat_flux": heat_val,
        })

    result = pd.DataFrame(rows)

    # 5. Save
    out = Path(output_path)
    result.to_csv(out, index=False)
    print(f"Saved {len(result)} synchronized rows to {out}")
    print(f"Trigger time: {trigger_time_str}, FPS: {fps}")

    return result


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Synchronize ned3-004 image and acoustic data")
    parser.add_argument(
        "--base-dir",
        default="Data/doi_10_5061_dryad_q573n5tvq__v20250613/ned3-004_BoilingAcousticsHydrophone",
        help="Path to ned3-004_BoilingAcousticsHydrophone directory",
    )
    parser.add_argument(
        "--output",
        default="synchronized_multimodal_data.csv",
        help="Output CSV path",
    )
    parser.add_argument(
        "--no-windowing",
        action="store_true",
        help="Use nearest-neighbor only instead of window aggregation",
    )
    args = parser.parse_args()

    base = Path(__file__).resolve().parent / args.base_dir
    synchronize_multimodal(
        base_dir=base,
        output_path=Path(__file__).resolve().parent / args.output,
        use_windowing=not args.no_windowing,
    )


if __name__ == "__main__":
    main()
