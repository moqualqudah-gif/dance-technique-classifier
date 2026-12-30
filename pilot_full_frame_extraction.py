import csv
import os

import cv2
import mediapipe as mp
import pandas as pd


VIDEO_FILE = "taylor7.mp4"
OLD_CSV_FILE = "taylor7_landmarks.csv"
OUTPUT_DIR = "pilot_outputs"
OUTPUT_CSV_FILE = os.path.join(OUTPUT_DIR, "taylor7_full_frame_landmarks.csv")
N_LANDMARKS = 33


def build_header():
    header = ["frame", "time_sec", "pose_detected"]
    for i in range(N_LANDMARKS):
        header += [f"x{i}", f"y{i}", f"z{i}", f"v{i}"]
    return header


def empty_landmark_values():
    values = []
    for _ in range(N_LANDMARKS):
        values += ["", "", "", ""]
    return values


def old_csv_gap_summary(csv_path):
    if not os.path.exists(csv_path):
        return None

    df = pd.read_csv(csv_path)
    if "frame" not in df.columns or len(df) < 2:
        return {
            "rows": len(df),
            "gap_count": 0,
            "missing_between_detected": 0,
            "max_gap": 0,
        }

    frame_diffs = df["frame"].diff().dropna()
    gaps = frame_diffs[frame_diffs > 1]
    return {
        "rows": len(df),
        "gap_count": int(len(gaps)),
        "missing_between_detected": int((gaps - 1).sum()),
        "max_gap": int(frame_diffs.max()),
    }


def process_video(video_path, output_csv):
    mp_pose = mp.solutions.pose
    cap = cv2.VideoCapture(video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    pose_rows = 0
    missing_pose_rows = 0
    frame_num = 0

    with mp_pose.Pose() as pose, open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(build_header())

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            time_sec = round(frame_num / fps, 3) if fps else ""
            results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if results.pose_landmarks:
                row = [frame_num, time_sec, 1]
                for lm in results.pose_landmarks.landmark:
                    row += [
                        round(lm.x, 4),
                        round(lm.y, 4),
                        round(lm.z, 4),
                        round(lm.visibility, 4),
                    ]
                pose_rows += 1
            else:
                row = [frame_num, time_sec, 0] + empty_landmark_values()
                missing_pose_rows += 1

            writer.writerow(row)
            frame_num += 1

    cap.release()

    return {
        "fps": fps,
        "video_frames": total_frames,
        "written_rows": frame_num,
        "pose_rows": pose_rows,
        "missing_pose_rows": missing_pose_rows,
        "pose_coverage": pose_rows / frame_num if frame_num else 0.0,
    }


def verify_full_frame_csv(csv_path):
    df = pd.read_csv(csv_path)
    frame_diffs = df["frame"].diff().dropna()
    gap_count = int((frame_diffs > 1).sum())
    max_gap = int(frame_diffs.max()) if len(frame_diffs) else 0
    return {
        "rows": len(df),
        "gap_count": gap_count,
        "max_gap": max_gap,
        "pose_detected_rows": int(df["pose_detected"].sum()),
        "missing_pose_rows": int((df["pose_detected"] == 0).sum()),
    }


def main():
    print("=== Full-Frame Extraction Pilot ===")
    print(f"Video: {VIDEO_FILE}")
    print(f"Output: {OUTPUT_CSV_FILE}")

    old_summary = old_csv_gap_summary(OLD_CSV_FILE)
    if old_summary:
        print("\nOld landmark CSV:")
        for key, value in old_summary.items():
            print(f"{key}: {value}")

    stats = process_video(VIDEO_FILE, OUTPUT_CSV_FILE)
    print("\nNew full-frame extraction:")
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"{key}: {value:.3f}")
        else:
            print(f"{key}: {value}")

    verified = verify_full_frame_csv(OUTPUT_CSV_FILE)
    print("\nVerification:")
    for key, value in verified.items():
        print(f"{key}: {value}")

    print("\nConclusion:")
    print("The pilot CSV preserves one row per video frame.")
    print("Failed pose detections are explicit rows instead of hidden frame gaps.")
    print("Feature engineering would still need to use frame/time information instead of collapsing rows after filtering.")


if __name__ == "__main__":
    main()
