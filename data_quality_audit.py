import glob
import os
import re

import cv2
import numpy as np
import pandas as pd


LANDMARKS = {
    "left_hip": 23,
    "right_hip": 24,
}

VISIBILITY_THRESHOLD = 0.5
CUT_THRESHOLD = 0.15
WINDOW_SECONDS = 30
ASSUMED_FPS = 24
WINDOW_FRAMES = WINDOW_SECONDS * ASSUMED_FPS


def infer_label(source_file):
    match = re.match(r"[a-z]+", source_file)
    return match.group(0) if match else "unknown"


def video_name_for_csv(source_file):
    return source_file.replace("_landmarks.csv", ".mp4")


def get_video_stats(video_path):
    if not os.path.exists(video_path):
        return np.nan, np.nan, np.nan

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()

    if not fps or np.isnan(fps):
        duration = np.nan
    else:
        duration = frame_count / fps

    return fps, frame_count, duration


def detect_cuts(df):
    left_hip_idx = LANDMARKS["left_hip"]
    right_hip_idx = LANDMARKS["right_hip"]
    left_hip = df[[f"x{left_hip_idx}", f"y{left_hip_idx}"]].values
    right_hip = df[[f"x{right_hip_idx}", f"y{right_hip_idx}"]].values
    hip_mid = (left_hip + right_hip) / 2

    displacement = np.linalg.norm(np.diff(hip_mid, axis=0), axis=1)
    cut_frames = np.zeros(len(df), dtype=bool)
    cut_frames[1:] = displacement > CUT_THRESHOLD
    return cut_frames


def audit_landmark_csv(csv_path, source_labels):
    source_file = os.path.basename(csv_path)
    label = source_labels.get(source_file, infer_label(source_file))
    video_file = video_name_for_csv(source_file)
    video_path = os.path.join(os.path.dirname(csv_path), video_file)
    fps, video_frames, video_duration = get_video_stats(video_path)

    df = pd.read_csv(csv_path)
    detected_rows = len(df)

    if "frame" in df.columns and detected_rows > 0:
        frame_diffs = df["frame"].diff().dropna()
        gap_count = int((frame_diffs > 1).sum())
        missing_between_detected = int((frame_diffs[frame_diffs > 1] - 1).sum())
        max_gap = int(frame_diffs.max()) if len(frame_diffs) else 0
    else:
        gap_count = 0
        missing_between_detected = 0
        max_gap = 0

    if video_frames and not np.isnan(video_frames) and video_frames > 0:
        detection_coverage = detected_rows / video_frames
    else:
        detection_coverage = np.nan

    left_hip_vis = df[f"v{LANDMARKS['left_hip']}"].values
    right_hip_vis = df[f"v{LANDMARKS['right_hip']}"].values
    reliable_hips = (left_hip_vis > VISIBILITY_THRESHOLD) & (right_hip_vis > VISIBILITY_THRESHOLD)
    reliability = float(np.mean(reliable_hips)) if detected_rows else 0.0

    filtered = df[reliable_hips].reset_index(drop=True)
    if len(filtered) > 1:
        cut_frames = detect_cuts(filtered)
        cut_count = int(np.sum(cut_frames))
    else:
        cut_frames = np.zeros(len(filtered), dtype=bool)
        cut_count = 0

    candidate_windows = len(filtered) // WINDOW_FRAMES
    windows_with_cuts = 0
    for i in range(candidate_windows):
        start = i * WINDOW_FRAMES
        end = start + WINDOW_FRAMES
        if np.any(cut_frames[start:end]):
            windows_with_cuts += 1

    fixed_window_seconds = WINDOW_FRAMES / fps if fps and not np.isnan(fps) else np.nan

    return {
        "label": label,
        "source_file": source_file,
        "video_file": video_file,
        "fps": fps,
        "video_frames": video_frames,
        "video_duration_sec": video_duration,
        "fixed_720_frame_window_sec": fixed_window_seconds,
        "detected_rows": detected_rows,
        "detection_coverage": detection_coverage,
        "gap_count": gap_count,
        "missing_between_detected": missing_between_detected,
        "max_gap": max_gap,
        "hip_reliability": reliability,
        "filtered_rows": len(filtered),
        "cut_count": cut_count,
        "candidate_windows": candidate_windows,
        "windows_with_cuts": windows_with_cuts,
    }


def print_table(title, df, columns=None, n=None):
    print(f"\n=== {title} ===")
    view = df if columns is None else df[columns]
    if n is not None:
        view = view.head(n)
    print(view.to_string(index=False))


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    features_path = os.path.join(root, "features.csv")

    if os.path.exists(features_path):
        features = pd.read_csv(features_path)
        source_labels = (
            features.groupby("source_file")["label"]
            .agg(lambda labels: labels.mode().iloc[0])
            .to_dict()
        )
    else:
        features = pd.DataFrame()
        source_labels = {}

    csv_paths = sorted(glob.glob(os.path.join(root, "*_landmarks.csv")))
    audit_df = pd.DataFrame(
        [audit_landmark_csv(csv_path, source_labels) for csv_path in csv_paths]
    )

    print("=== Dataset Quality Audit ===")
    print(f"Landmark CSV files: {len(audit_df)}")

    if not features.empty:
        print(f"Feature windows: {len(features)}")
        print("\nFeature windows per class:")
        print(features["label"].value_counts().to_string())

        sources_per_class = features.groupby("label")["source_file"].nunique()
        print("\nSource files per class:")
        print(sources_per_class.to_string())

        top_sources = (
            features.groupby(["label", "source_file"])
            .size()
            .reset_index(name="feature_windows")
            .sort_values("feature_windows", ascending=False)
        )
        print_table(
            "Largest Source Contributors",
            top_sources,
            columns=["label", "source_file", "feature_windows"],
            n=10,
        )

    fps_counts = audit_df["fps"].round(3).value_counts().sort_index()
    print("\n=== FPS Audit ===")
    print("Unique FPS values:")
    print(fps_counts.to_string())
    not_nominal_24 = audit_df[np.abs(audit_df["fps"] - 24) > 0.1]
    print(f"\nFiles not near 24 fps: {len(not_nominal_24)} / {len(audit_df)}")
    print(
        "Fixed 720-frame window duration range: "
        f"{audit_df['fixed_720_frame_window_sec'].min():.1f}s to "
        f"{audit_df['fixed_720_frame_window_sec'].max():.1f}s"
    )

    missing_summary = {
        "files_with_frame_gaps": int((audit_df["gap_count"] > 0).sum()),
        "total_missing_between_detected_rows": int(audit_df["missing_between_detected"].sum()),
        "largest_single_gap_frames": int(audit_df["max_gap"].max()),
        "median_detection_coverage": audit_df["detection_coverage"].median(),
    }
    print("\n=== Missing Pose Frame Audit ===")
    for key, value in missing_summary.items():
        if isinstance(value, float):
            print(f"{key}: {value:.3f}")
        else:
            print(f"{key}: {value}")

    worst_gaps = audit_df.sort_values("max_gap", ascending=False)
    print_table(
        "Worst Frame Gaps",
        worst_gaps,
        columns=[
            "label",
            "source_file",
            "detected_rows",
            "detection_coverage",
            "gap_count",
            "missing_between_detected",
            "max_gap",
        ],
        n=10,
    )

    print("\n=== Cut Audit ===")
    total_candidate_windows = int(audit_df["candidate_windows"].sum())
    total_windows_with_cuts = int(audit_df["windows_with_cuts"].sum())
    total_cuts = int(audit_df["cut_count"].sum())
    print(f"Detected cut frames: {total_cuts}")
    print(f"Candidate windows under current 24 fps logic: {total_candidate_windows}")
    print(f"Candidate windows containing at least one cut: {total_windows_with_cuts}")
    if total_candidate_windows:
        print(f"Fraction of candidate windows with cuts: {total_windows_with_cuts / total_candidate_windows:.3f}")

    worst_cuts = audit_df.sort_values("cut_count", ascending=False)
    print_table(
        "Highest Cut Counts",
        worst_cuts,
        columns=[
            "label",
            "source_file",
            "cut_count",
            "candidate_windows",
            "windows_with_cuts",
            "hip_reliability",
        ],
        n=10,
    )

    print("\n=== Interpretation ===")
    print("- Source-level validation is harder because many windows share the same source.")
    print("- FPS variation means a fixed 720-row window is not always 30 seconds of video.")
    print("- Missing pose detections create frame gaps that distort velocities and accelerations.")
    print("- Detected cuts remain inside many candidate windows, which can mix shots and camera views.")


if __name__ == "__main__":
    main()
