import cv2
import mediapipe as mp
import csv
import os

mp_pose = mp.solutions.pose

def process_video(video_path, output_csv):
    """Extract MediaPipe landmarks from a video and save to CSV."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_num = 0

    with mp_pose.Pose() as pose, open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)

        # header row: frame, timestamp, then x/y/z/visibility for all 33 landmarks
        header = ["frame", "time_sec"]
        for i in range(33):
            header += [f"x{i}", f"y{i}", f"z{i}", f"v{i}"]
        writer.writerow(header)

        while True:
            ret, frame = cap.read()
            if not ret: break

            results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if results.pose_landmarks:
                row = [frame_num, round(frame_num/fps, 3)]
                for lm in results.pose_landmarks.landmark:
                    row += [round(lm.x, 4), round(lm.y, 4), round(lm.z, 4), round(lm.visibility, 4)]
                writer.writerow(row)

            frame_num += 1

    cap.release()

# find all mp4 files and process ones that dont have a CSV yet
mp4_files = [f for f in os.listdir('.') if f.endswith('.mp4')]

for mp4 in sorted(mp4_files):
    csv_name = mp4.replace('.mp4', '_landmarks.csv')
    if os.path.exists(csv_name):
        print(f"Skipping {mp4}, CSV already exists")
    else:
        print(f"Processing {mp4}...")
        process_video(mp4, csv_name)
        print(f"  Saved {csv_name}")
