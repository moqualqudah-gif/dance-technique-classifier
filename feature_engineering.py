import numpy as np
import pandas as pd
import os
import warnings

warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)

# MediaPipe landmark indices we care about
# Full map: https://developers.google.com/mediapipe/solutions/vision/pose_landmarker
LANDMARKS = {
    'nose': 0,
    'left_shoulder': 11, 'right_shoulder': 12,
    'left_elbow': 13, 'right_elbow': 14,
    'left_wrist': 15, 'right_wrist': 16,
    'left_hip': 23, 'right_hip': 24,
    'left_knee': 25, 'right_knee': 26,
    'left_ankle': 27, 'right_ankle': 28
}

VISIBILITY_THRESHOLD = 0.5
RELIABILITY_THRESHOLD = 0.5
CUT_THRESHOLD = 0.15


def get_landmark(df, name):
    """Return x,y,z array for a named landmark across all frames."""
    idx = LANDMARKS[name]
    return df[[f'x{idx}', f'y{idx}', f'z{idx}']].values

def get_visibility(df, name):
    """Return MediaPipe confidence scores (0-1) for a named landmark."""
    idx = LANDMARKS[name]
    return df[f'v{idx}'].values

def get_landmark_masked(df, name):
    """
    Return x,y,z array for a named landmark, with rows set to NaN
    where visibility is below threshold.
    """
    idx = LANDMARKS[name]
    pos = df[[f'x{idx}', f'y{idx}', f'z{idx}']].values.copy()
    vis = df[f'v{idx}'].values
    pos[vis < VISIBILITY_THRESHOLD] = np.nan
    return pos



def detect_cuts(df):
    """
    Detect editorial cuts and sudden camera jumps by measuring
    frame-to-frame hip midpoint displacement.
    """
    l_hip_idx = LANDMARKS['left_hip']
    r_hip_idx = LANDMARKS['right_hip']
    l_hip = df[[f'x{l_hip_idx}', f'y{l_hip_idx}']].values
    r_hip = df[[f'x{r_hip_idx}', f'y{r_hip_idx}']].values
    hip_mid = (l_hip + r_hip) / 2

    displacement = np.linalg.norm(np.diff(hip_mid, axis=0), axis=1)
    cut_frames = np.zeros(len(df), dtype=bool)
    cut_frames[1:] = displacement > CUT_THRESHOLD
    return cut_frames

def safe_angle_between(a, b, c):
    """Compute angle in degrees at joint b between points a, b, c."""
    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba, axis=1, keepdims=True)
    norm_bc = np.linalg.norm(bc, axis=1, keepdims=True)
    cos_angle = np.einsum('ij,ij->i', ba, bc) / (norm_ba[:,0] * norm_bc[:,0] + 1e-8)
    angles = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
    nan_mask = (np.any(np.isnan(a), axis=1) |
                np.any(np.isnan(b), axis=1) |
                np.any(np.isnan(c), axis=1))
    angles[nan_mask] = np.nan
    return angles

def compute_velocity(positions, cut_frames=None):
    """Frame-to-frame Euclidean speed for a joint. Cut frames zeroed out."""
    diff = np.diff(positions, axis=0)
    speed = np.linalg.norm(diff, axis=1)
    speed = np.append(speed, speed[-1])
    if cut_frames is not None:
        speed[cut_frames] = 0.0
    nan_mask = np.any(np.isnan(positions), axis=1)
    speed[nan_mask] = np.nan
    return speed

def compute_acceleration(velocity):
    """Frame-to-frame change in velocity (acceleration)."""
    acc = np.diff(velocity)
    acc = np.append(acc, acc[-1] if not np.isnan(acc[-1]) else np.nan)
    return acc

def compute_peak_deceleration(velocity):
    """Maximum negative acceleration. Captures Limon suspension."""
    acc = np.diff(velocity)
    acc = acc[~np.isnan(acc)]
    if len(acc) == 0:
        return 0.0
    return float(np.min(acc))

# ── TEMPORAL FEATURES (partial fix for aggregation limitation) ───────────
# these capture ordering information within the window that raw statistics miss
# full fix would require a sequence model like LSTM (noted as future work)

def zero_crossing_rate(velocity):
    """
    Count how often velocity crosses its own mean value.
    High rate = rapid alternation between fast and slow movement (rhythmic phrasing).
    Low rate = sustained movement quality (Limon suspension, Graham holds).
    """
    clean = velocity[~np.isnan(velocity)]
    if len(clean) < 2:
        return 0.0
    mean_vel = np.mean(clean)
    crossings = np.sum(np.diff(np.sign(clean - mean_vel)) != 0)
    return float(crossings) / len(clean)

def high_low_velocity_ratio(velocity):
    """
    Fraction of window spent in high velocity state.
    Distinguishes mostly-active movement from mostly-sustained.
    Threshold is velocity mean + half of std.
    """
    clean = velocity[~np.isnan(velocity)]
    if len(clean) < 2:
        return 0.0
    threshold = np.mean(clean) + 0.5 * np.std(clean)
    high_frames = np.sum(clean > threshold)
    return float(high_frames) / len(clean)

def velocity_autocorrelation(velocity, lag=5):
    """
    Correlation of velocity at time t with velocity at time t+lag.
    High autocorrelation = sustained phrases (smooth, continuous movement).
    Low autocorrelation = rapid changes (percussive, broken movement).
    """
    clean = velocity[~np.isnan(velocity)]
    if len(clean) < lag + 2:
        return 0.0
    a = clean[:-lag]
    b = clean[lag:]
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])

def longest_sustained_motion(velocity):
    """
    Longest continuous sequence of above-threshold velocity in frames.
    Captures phrase length. Graham has shorter bursts, Limon longer swings.
    Normalized by window length to be camera-rate independent.
    """
    clean = velocity[~np.isnan(velocity)]
    if len(clean) < 2:
        return 0.0
    threshold = np.mean(clean)
    above = clean > threshold
    longest = 0
    current = 0
    for val in above:
        if val:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return float(longest) / len(clean)

def acceleration_sign_changes(velocity):
    """
    How often acceleration flips between positive and negative.
    Captures movement punctuation. Graham contraction/release cycles
    create many sign changes. Cunningham metrically even pacing creates fewer.
    """
    acc = np.diff(velocity)
    clean = acc[~np.isnan(acc)]
    if len(clean) < 2:
        return 0.0
    sign_changes = np.sum(np.diff(np.sign(clean)) != 0)
    return float(sign_changes) / len(clean)

def aggregate(arr):
    """Summarize a time-series into [mean, std, min, max, range]."""
    if arr.ndim > 1:
        arr = arr.flatten()
    clean = arr[~np.isnan(arr)]
    if len(clean) == 0:
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    return [np.mean(clean), np.std(clean), np.min(clean), np.max(clean),
            np.max(clean) - np.min(clean)]

def compute_reliability(df):
    """Compute fraction of frames where both hips are reliably tracked."""
    left_hip_vis = get_visibility(df, 'left_hip')
    right_hip_vis = get_visibility(df, 'right_hip')
    reliable = (left_hip_vis > VISIBILITY_THRESHOLD) & (right_hip_vis > VISIBILITY_THRESHOLD)
    return float(np.mean(reliable))

def extract_features_from_window(df_window, label, cut_frames_window):
    """Extract a fixed-size feature vector from one 30-second window."""
    if len(df_window) < 30:
        return None

    nose = get_landmark_masked(df_window, 'nose')
    l_shoulder = get_landmark_masked(df_window, 'left_shoulder')
    r_shoulder = get_landmark_masked(df_window, 'right_shoulder')
    l_elbow = get_landmark_masked(df_window, 'left_elbow')
    r_elbow = get_landmark_masked(df_window, 'right_elbow')
    l_wrist = get_landmark_masked(df_window, 'left_wrist')
    r_wrist = get_landmark_masked(df_window, 'right_wrist')
    l_hip = get_landmark_masked(df_window, 'left_hip')
    r_hip = get_landmark_masked(df_window, 'right_hip')
    l_knee = get_landmark_masked(df_window, 'left_knee')
    r_knee = get_landmark_masked(df_window, 'right_knee')
    l_ankle = get_landmark_masked(df_window, 'left_ankle')
    r_ankle = get_landmark_masked(df_window, 'right_ankle')

    hip_mid = np.nanmean(np.stack([l_hip, r_hip]), axis=0)
    shoulder_mid = np.nanmean(np.stack([l_shoulder, r_shoulder]), axis=0)
    torso_length = np.linalg.norm(shoulder_mid - hip_mid, axis=1, keepdims=True) + 1e-8

    baseline_y = np.nanmedian(hip_mid[:10, 1])
    hip_vertical = (hip_mid[:, 1] - baseline_y) / torso_length[:, 0]

    l_ankle_hip_dist = np.linalg.norm(l_ankle - l_hip, axis=1) / torso_length[:, 0]
    r_ankle_hip_dist = np.linalg.norm(r_ankle - r_hip, axis=1) / torso_length[:, 0]
    ankle_hip_dist = np.nanmean(np.stack([l_ankle_hip_dist, r_ankle_hip_dist]), axis=0)

    left_elbow_angle = safe_angle_between(l_shoulder, l_elbow, l_wrist)
    right_elbow_angle = safe_angle_between(r_shoulder, r_elbow, r_wrist)
    left_knee_angle = safe_angle_between(l_hip, l_knee, l_ankle)
    right_knee_angle = safe_angle_between(r_hip, r_knee, r_ankle)
    left_shoulder_angle = safe_angle_between(l_elbow, l_shoulder, l_hip)
    right_shoulder_angle = safe_angle_between(r_elbow, r_shoulder, r_hip)
    left_hip_angle = safe_angle_between(l_shoulder, l_hip, l_knee)
    right_hip_angle = safe_angle_between(r_shoulder, r_hip, r_knee)
    spine_angle = safe_angle_between(hip_mid, shoulder_mid, nose)

    spine_hip_diff = np.abs(spine_angle - (left_hip_angle + right_hip_angle) / 2)

    l_shoulder_r_hip_opposition = np.abs(l_shoulder[:, 1] - r_hip[:, 1]) / torso_length[:, 0]
    r_shoulder_l_hip_opposition = np.abs(r_shoulder[:, 1] - l_hip[:, 1]) / torso_length[:, 0]
    contralateral_opposition = np.nanmean(
        np.stack([l_shoulder_r_hip_opposition, r_shoulder_l_hip_opposition]), axis=0)

    avg_leg_angle = np.nanmean(np.stack([left_knee_angle, right_knee_angle]), axis=0)
    spine_leg_independence = np.abs(spine_angle - avg_leg_angle)

    lateral_tilt = np.abs(l_shoulder[:, 1] - r_shoulder[:, 1]) / torso_length[:, 0]

    hip_vel = compute_velocity(hip_mid, cut_frames_window)
    l_wrist_vel = compute_velocity(l_wrist, cut_frames_window)
    r_wrist_vel = compute_velocity(r_wrist, cut_frames_window)
    spine_vel = compute_velocity(shoulder_mid, cut_frames_window)
    avg_wrist_vel = np.nanmean(np.stack([l_wrist_vel, r_wrist_vel]), axis=0)

    hip_acc = compute_acceleration(hip_vel)
    wrist_acc = compute_acceleration(avg_wrist_vel)
    spine_acc = compute_acceleration(spine_vel)

    hip_peak_decel = compute_peak_deceleration(hip_vel)
    wrist_peak_decel = compute_peak_deceleration(avg_wrist_vel)

    wrist_hip_vel_ratio = avg_wrist_vel / (hip_vel + 1e-8)

    shoulder_vec = r_shoulder - l_shoulder
    hip_vec = r_hip - l_hip
    upper_lower_diff = np.linalg.norm(shoulder_vec - hip_vec, axis=1)

    left_wrist_norm = (l_wrist - hip_mid) / torso_length
    right_wrist_norm = (r_wrist - hip_mid) / torso_length
    wrist_asymmetry = np.linalg.norm(left_wrist_norm + right_wrist_norm, axis=1)

    head_norm = (nose - hip_mid) / torso_length

    # ── TEMPORAL FEATURES ────────────────────────────────────────────────
    # capture ordering information that aggregation would otherwise lose
    hip_zcr = zero_crossing_rate(hip_vel)
    wrist_zcr = zero_crossing_rate(avg_wrist_vel)
    hip_hl_ratio = high_low_velocity_ratio(hip_vel)
    wrist_hl_ratio = high_low_velocity_ratio(avg_wrist_vel)
    hip_autocorr = velocity_autocorrelation(hip_vel)
    wrist_autocorr = velocity_autocorrelation(avg_wrist_vel)
    hip_sustained = longest_sustained_motion(hip_vel)
    wrist_sustained = longest_sustained_motion(avg_wrist_vel)
    hip_sign_changes = acceleration_sign_changes(hip_vel)
    wrist_sign_changes = acceleration_sign_changes(avg_wrist_vel)

    features = []
    for arr in [
        left_elbow_angle, right_elbow_angle,
        left_knee_angle, right_knee_angle,
        left_shoulder_angle, right_shoulder_angle,
        left_hip_angle, right_hip_angle,
        spine_angle,
        spine_hip_diff,
        contralateral_opposition,
        spine_leg_independence,
        lateral_tilt,
        ankle_hip_dist,
        hip_vertical,
        upper_lower_diff,
        wrist_asymmetry,
        hip_vel, avg_wrist_vel, spine_vel,
        hip_acc, wrist_acc, spine_acc,
        wrist_hip_vel_ratio,
        head_norm[:, 0], head_norm[:, 1], head_norm[:, 2]
    ]:
        features.extend(aggregate(arr))

    # scalar features (already window-level summaries)
    features.append(hip_peak_decel)
    features.append(wrist_peak_decel)
    features.append(hip_zcr)
    features.append(wrist_zcr)
    features.append(hip_hl_ratio)
    features.append(wrist_hl_ratio)
    features.append(hip_autocorr)
    features.append(wrist_autocorr)
    features.append(hip_sustained)
    features.append(wrist_sustained)
    features.append(hip_sign_changes)
    features.append(wrist_sign_changes)

    features.append(label)
    return features

def process_csv(csv_path, label, window_seconds=30, fps=24, motion_threshold=0.005):
    """
    Split a landmark CSV into 30-second windows and extract feature vectors.
    Applies reliability check, visibility filtering, body switch detection,
    cut detection, and motion filtering before feature extraction.
    """
    df = pd.read_csv(csv_path)

    reliability = compute_reliability(df)
    if reliability < RELIABILITY_THRESHOLD:
        print(f"  {csv_path}: reliability {reliability:.2f} below threshold, skipping")
        return []

    # filter low confidence frames using hip visibility
    left_hip_vis = get_visibility(df, 'left_hip')
    right_hip_vis = get_visibility(df, 'right_hip')
    df = df[(left_hip_vis > VISIBILITY_THRESHOLD) &
            (right_hip_vis > VISIBILITY_THRESHOLD)].reset_index(drop=True)
    
    # detect cuts in the filtered data
    cut_frames = detect_cuts(df)
    n_cuts = int(np.sum(cut_frames))

    window_frames = window_seconds * fps
    rows = []
    n_windows = len(df) // window_frames
    skipped = 0

    for i in range(n_windows):
        start = i * window_frames
        end = start + window_frames
        window = df.iloc[start:end]
        cut_frames_window = cut_frames[start:end]

        joint_groups = [
            (LANDMARKS['left_hip'], LANDMARKS['right_hip']),
            (LANDMARKS['left_wrist'], LANDMARKS['right_wrist']),
            (LANDMARKS['left_shoulder'], LANDMARKS['right_shoulder'])
        ]

        velocities = []
        for l_idx, r_idx in joint_groups:
            l_pos = window[[f'x{l_idx}', f'y{l_idx}', f'z{l_idx}']].values
            r_pos = window[[f'x{r_idx}', f'y{r_idx}', f'z{r_idx}']].values
            mid_pos = (l_pos + r_pos) / 2
            vel = np.mean(np.linalg.norm(np.diff(mid_pos, axis=0), axis=1))
            velocities.append(vel)

        if all(v < motion_threshold for v in velocities):
            skipped += 1
            continue

        result = extract_features_from_window(window, label, cut_frames_window)
        if result:
            rows.append([os.path.basename(csv_path), i] + result)

    print(f"  {csv_path}: {len(rows)} windows kept, {skipped} skipped, {n_cuts} cuts, reliability {reliability:.2f}")
    return rows

# maps technique labels to their corresponding landmark CSV files
files = {
    'graham': ['graham_landmarks.csv', 'graham1_landmarks.csv', 'graham2_landmarks.csv',
               'graham3_landmarks.csv', 'graham4_landmarks.csv', 'graham5_landmarks.csv',
               'graham6_landmarks.csv', 'graham7_landmarks.csv', 'graham8_landmarks.csv',
               'graham9_landmarks.csv', 'graham10_landmarks.csv', 'graham11_landmarks.csv',
               'graham12_landmarks.csv', 'graham13_landmarks.csv', 'graham14_landmarks.csv',
               'graham15_landmarks.csv', 'graham16_landmarks.csv', 'graham17_landmarks.csv',
               'graham18_landmarks.csv'],
    'limon': ['limon_landmarks.csv', 'limon1_landmarks.csv', 'limon2_landmarks.csv',
              'limon3_landmarks.csv', 'limon4_landmarks.csv'],
    'horton': ['horton_landmarks.csv', 'horton1_landmarks.csv', 'horton2_landmarks.csv',
               'horton3_landmarks.csv', 'horton4_landmarks.csv', 'horton5_landmarks.csv',
               'horton6_landmarks.csv', 'horton7_landmarks.csv', 'horton8_landmarks.csv',
               'horton9_landmarks.csv', 'horton10_landmarks.csv', 'horton11_landmarks.csv',
               'horton12_landmarks.csv', 'horton13_landmarks.csv', 'horton14_landmarks.csv',
               'horton15_landmarks.csv', 'horton16_landmarks.csv', 'horton17_landmarks.csv'],
    'cunningham': ['cunningham_landmarks.csv', 'cunningham1_landmarks.csv', 'cunningham2_landmarks.csv',
                   'cunningham3_landmarks.csv', 'cunningham4_landmarks.csv', 'cunningham5_landmarks.csv',
                   'cunningham6_landmarks.csv', 'cunningham7_landmarks.csv', 'cunningham8_landmarks.csv'],
    'taylor': ['taylor_landmarks.csv', 'taylor1_landmarks.csv', 'taylor2_landmarks.csv',
               'taylor3_landmarks.csv', 'taylor4_landmarks.csv', 'taylor5_landmarks.csv',
               'taylor6_landmarks.csv', 'taylor7_landmarks.csv', 'taylor8_landmarks.csv']
}

rows = []
for label, csv_list in files.items():
    print(f"\nProcessing {label}:")
    for csv_file in csv_list:
        if os.path.exists(csv_file):
            rows.extend(process_csv(csv_file, label))
        else:
            print(f"  Missing: {csv_file}")

n_features = len(rows[0]) - 3
col_names = ['source_file', 'window_id'] + [f'f{i}' for i in range(n_features)] + ['label']
out_df = pd.DataFrame(rows, columns=col_names)
out_df.to_csv('features.csv', index=False)
print(f"\nDone. {len(rows)} samples, {n_features} features each.")
print(out_df['label'].value_counts())
