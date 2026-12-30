import os
import pandas as pd

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import LeaveOneOut, LeaveOneGroupOut, cross_val_score, StratifiedKFold, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.pipeline import make_pipeline

# load feature matrix
df = pd.read_csv('features.csv')
feature_cols = [col for col in df.columns if col.startswith('f')]
X = df[feature_cols].values
y = df['label'].values
groups = df['source_file'].values

# encode string labels to integers
le = LabelEncoder()
y_encoded = le.fit_transform(y)

random_baseline = 1 / len(le.classes_)
majority_baseline = df['label'].value_counts(normalize=True).max()
print("=== Baselines ===")
print(f"Random Baseline: {random_baseline:.2f}")
print(f"Majority-Class Baseline: {majority_baseline:.2f}\n")

# tune K using stratified cross validation
# stratified ensures each fold has proportional class representation
print("=== Tuning K for KNN ===")
k_values = [3, 5, 7, 9, 11, 13, 15]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
best_k = 3
best_score = 0

for k in k_values:
    knn = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=k, weights='distance')
    )
    scores = cross_val_score(knn, X, y_encoded, cv=cv)
    mean_score = scores.mean()
    print(f"  K={k}: {mean_score:.3f}")
    if mean_score > best_score:
        best_score = mean_score
        best_k = k

print(f"\nBest K: {best_k} with score {best_score:.3f}")

# evaluate with best K using LOO
loo = LeaveOneOut()
print(f"\n=== KNN (k={best_k}) ===")
knn = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=best_k, weights='distance')
)
knn_scores = cross_val_score(knn, X, y_encoded, cv=loo)
print(f"LOO Accuracy: {knn_scores.mean():.2f}")

print("\n=== SVM (RBF kernel) ===")
svm = make_pipeline(
    StandardScaler(),
    SVC(kernel='rbf', class_weight='balanced', probability=True)
)
svm_scores = cross_val_score(svm, X, y_encoded, cv=loo)
print(f"LOO Accuracy: {svm_scores.mean():.2f}")

print("\n=== Confusion Matrix (SVM, LOO) ===")
y_pred_loo = cross_val_predict(svm, X, y_encoded, cv=loo)
print(confusion_matrix(y_encoded, y_pred_loo))
print("\nClasses:", le.classes_)

print("\n=== Classification Report (SVM, LOO) ===")
print(classification_report(y_encoded, y_pred_loo, target_names=le.classes_))

# Stricter evaluation: hold out entire source CSV/video at a time.
# This tests whether the model generalizes to unseen source clips.
logo = LeaveOneGroupOut()

print("\n=== Source-Level Validation (Leave One Source File Out) ===")
knn_group_scores = cross_val_score(knn, X, y_encoded, cv=logo, groups=groups)
print(f"KNN Mean Per-Source Accuracy: {knn_group_scores.mean():.2f}")

svm_group_scores = cross_val_score(svm, X, y_encoded, cv=logo, groups=groups)
print(f"SVM Mean Per-Source Accuracy: {svm_group_scores.mean():.2f}")

print("\n=== Confusion Matrix (SVM, Source-Level) ===")
y_pred_group = cross_val_predict(svm, X, y_encoded, cv=logo, groups=groups)
print(f"SVM Pooled Source-Level Accuracy: {accuracy_score(y_encoded, y_pred_group):.2f}")
print(confusion_matrix(y_encoded, y_pred_group))

print("\n=== Classification Report (SVM, Source-Level) ===")
print(classification_report(y_encoded, y_pred_group, target_names=le.classes_))

# Robustness check: repeat evaluation with equal class counts.
# This tests whether above-chance performance is mainly caused by class imbalance.
n_per_class = df['label'].value_counts().min()
balanced_df = pd.concat(
    [
        group.sample(n=n_per_class, random_state=42)
        for _, group in df.groupby('label')
    ],
    ignore_index=True
)

X_balanced = balanced_df[feature_cols].values
y_balanced = balanced_df['label'].values
y_balanced_encoded = le.transform(y_balanced)
groups_balanced = balanced_df['source_file'].values

balanced_majority_baseline = balanced_df['label'].value_counts(normalize=True).max()

print("\n=== Class-Balanced Robustness Check ===")
print(f"Samples Per Class: {n_per_class}")
print(f"Total Samples: {len(balanced_df)}")
print("Class Counts:")
print(balanced_df['label'].value_counts())
print(f"Random Baseline: {random_baseline:.2f}")
print(f"Majority-Class Baseline: {balanced_majority_baseline:.2f}")

knn_balanced_loo_scores = cross_val_score(knn, X_balanced, y_balanced_encoded, cv=LeaveOneOut())
svm_balanced_loo_scores = cross_val_score(svm, X_balanced, y_balanced_encoded, cv=LeaveOneOut())
print(f"KNN Window-Level LOO Accuracy: {knn_balanced_loo_scores.mean():.2f}")
print(f"SVM Window-Level LOO Accuracy: {svm_balanced_loo_scores.mean():.2f}")

knn_balanced_group_scores = cross_val_score(
    knn, X_balanced, y_balanced_encoded, cv=logo, groups=groups_balanced
)
svm_balanced_group_scores = cross_val_score(
    svm, X_balanced, y_balanced_encoded, cv=logo, groups=groups_balanced
)
y_pred_balanced_group = cross_val_predict(
    svm, X_balanced, y_balanced_encoded, cv=logo, groups=groups_balanced
)
print(f"KNN Mean Per-Source Accuracy: {knn_balanced_group_scores.mean():.2f}")
print(f"SVM Mean Per-Source Accuracy: {svm_balanced_group_scores.mean():.2f}")
print(f"SVM Pooled Source-Level Accuracy: {accuracy_score(y_balanced_encoded, y_pred_balanced_group):.2f}")
