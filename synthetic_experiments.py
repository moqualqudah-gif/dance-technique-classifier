import os
import numpy as np

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import LeaveOneOut, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
import warnings
warnings.filterwarnings('ignore')

# ── SYNTHETIC DATA GENERATION ────────────────────────────────────────────
# Generates Gaussian clusters in feature space to match dimensionality of
# real data (147 features, 5 classes). Each cluster represents one synthetic
# technique. Controlled properties allow isolating classifier behavior from
# domain-specific data issues.

N_FEATURES = 147
N_CLASSES = 5
RANDOM_SEED = 42

def generate_clusters(n_samples_per_class, separation, noise, n_features=N_FEATURES, n_classes=N_CLASSES, seed=RANDOM_SEED):
    """
    Generate synthetic classification dataset with controlled cluster properties.

    Parameters:
        n_samples_per_class : int, samples per cluster (balanced classes)
        separation          : float, distance between cluster centers
        noise               : float, standard deviation within each cluster
        n_features          : int, dimensionality of feature space
        n_classes           : int, number of clusters/classes
        seed                : int, random seed for reproducibility

    Returns:
        X : numpy array of shape (n_samples_per_class * n_classes, n_features)
        y : numpy array of labels
    """
    rng = np.random.RandomState(seed)

    # generate cluster centers: random points scaled by separation
    # centers are placed in random directions at distance 'separation' from origin
    centers = rng.randn(n_classes, n_features)
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * separation

    X = []
    y = []
    for class_idx in range(n_classes):
        # sample n_samples_per_class points from Gaussian around center
        points = rng.randn(n_samples_per_class, n_features) * noise + centers[class_idx]
        X.append(points)
        y.extend([class_idx] * n_samples_per_class)

    return np.vstack(X), np.array(y)

def evaluate(X, y, use_loo=False):
    """
    Evaluate both KNN and SVM on given dataset.
    Uses stratified 5-fold CV by default, LOO if requested.
    Returns mean accuracy for each classifier.
    """
    knn = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5, weights='distance')
    )
    svm = make_pipeline(
        StandardScaler(),
        SVC(kernel='rbf', class_weight='balanced')
    )

    if use_loo:
        cv = LeaveOneOut()
    else:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    knn_acc = cross_val_score(knn, X, y, cv=cv).mean()
    svm_acc = cross_val_score(svm, X, y, cv=cv).mean()

    return knn_acc, svm_acc

# ── EXPERIMENT 1: CLUSTER SEPARABILITY ────────────────────────────────────
# Tests how classifier performance scales with distance between class centers.
# Near zero = heavily overlapping classes (hard problem)
# Large = well separated classes (easy problem)
# Directly relevant to the Limon/Cunningham confusion seen in real data,
# which corresponds to low cluster separation in the true feature space.
print("=" * 60)
print("EXPERIMENT 1: Cluster Separability")
print("=" * 60)
print("Fixed: 80 samples/class, noise=1.0")
print(f"{'Separation':<14} {'KNN Accuracy':<16} {'SVM Accuracy'}")
print("-" * 46)

separation_levels = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]
for sep in separation_levels:
    X, y = generate_clusters(n_samples_per_class=80, separation=sep, noise=1.0)
    knn_acc, svm_acc = evaluate(X, y)
    print(f"{sep:<14.2f} {knn_acc:<16.3f} {svm_acc:.3f}")

# ── EXPERIMENT 2: SAMPLE SIZE ─────────────────────────────────────────────
# Tests how much data the classifier needs to perform well.
# Directly relevant to the real data situation where we have 408 samples
# total (~80 per class). Shows whether more data would help.
print("\n" + "=" * 60)
print("EXPERIMENT 2: Sample Size")
print("=" * 60)
print("Fixed: separation=2.0, noise=1.0")
print(f"{'Samples/Class':<16} {'KNN Accuracy':<16} {'SVM Accuracy'}")
print("-" * 48)

sample_sizes = [10, 25, 50, 100, 250, 500, 1000]
for n in sample_sizes:
    X, y = generate_clusters(n_samples_per_class=n, separation=2.0, noise=1.0)
    knn_acc, svm_acc = evaluate(X, y)
    print(f"{n:<16} {knn_acc:<16.3f} {svm_acc:.3f}")

# ── EXPERIMENT 3: INTRA-CLASS NOISE ───────────────────────────────────────
# Tests how classifier performance degrades as within-class variance grows.
# Low noise = tight clusters, high noise = diffuse clusters.
# Mirrors the real data situation where dancers within the same technique
# move differently (intra-class variance) even when executing the same vocabulary.
print("\n" + "=" * 60)
print("EXPERIMENT 3: Intra-Class Noise")
print("=" * 60)
print("Fixed: 80 samples/class, separation=2.0")
print(f"{'Noise (std)':<14} {'KNN Accuracy':<16} {'SVM Accuracy'}")
print("-" * 46)

noise_levels = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
for noise in noise_levels:
    X, y = generate_clusters(n_samples_per_class=80, separation=2.0, noise=noise)
    knn_acc, svm_acc = evaluate(X, y)
    print(f"{noise:<14.2f} {knn_acc:<16.3f} {svm_acc:.3f}")

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print("""
These synthetic experiments test the fundamental behavior of the KNN and
SVM classifiers in controlled conditions, independent of the dance domain.

Experiment 1 shows how separability affects accuracy: easy problems (well
separated classes) should yield near-perfect accuracy, validating the
method on tractable inputs.

Experiment 2 establishes the sample size requirement: accuracy plateaus
once enough data is available. Comparing the plateau point to the real
dataset size (~80 per class) indicates whether more real data would help.

Experiment 3 reveals sensitivity to intra-class variance, which is the
core challenge in the real data where dancers vary significantly within
each technique.
""")
