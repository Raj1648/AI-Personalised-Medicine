import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

# -------------------------------
# Load trained model artifacts
# -------------------------------
artifacts = joblib.load("models/drug_models.joblib")

X_test = artifacts["X_test"]
y_test = artifacts["y_test"]
model_classifier = artifacts["clf"]

# -------------------------------
# Prepare data
# -------------------------------
class_labels = np.unique(y_test)
y_test_binarized = label_binarize(y_test, classes=class_labels)
y_pred_proba = model_classifier.predict_proba(X_test)

# -------------------------------
# Compute ROC
# -------------------------------
fpr_dict = {}
tpr_dict = {}
auc_dict = {}

for i in range(len(class_labels)):
    fpr_dict[i], tpr_dict[i], _ = roc_curve(y_test_binarized[:, i], y_pred_proba[:, i])
    auc_dict[i] = auc(fpr_dict[i], tpr_dict[i])

avg_auc = np.mean(list(auc_dict.values()))

# -------------------------------
# Create PPT-ready plot
# -------------------------------
plt.figure(figsize=(7, 6))

# Plot each class (limit clutter if many classes)
max_classes_to_show = min(5, len(class_labels))

for i in range(max_classes_to_show):
    plt.plot(
        fpr_dict[i],
        tpr_dict[i],
        linewidth=2,
        label=f"{class_labels[i]} (AUC = {auc_dict[i]:.2f})",
    )

# Baseline (random classifier)
plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1.5)

# Labels and title
plt.xlabel("False Positive Rate", fontsize=12)
plt.ylabel("True Positive Rate", fontsize=12)
plt.title("ROC Curve — Drug Recommendation Model", fontsize=14, fontweight="bold")

# Legend
plt.legend(loc="lower right", fontsize=9)

# Grid for clarity
plt.grid(alpha=0.3)

# Add average AUC text box
plt.text(
    0.6,
    0.2,
    f"Average AUC = {avg_auc:.3f}",
    fontsize=11,
    bbox=dict(boxstyle="round,pad=0.3"),
)

# Tight layout
plt.tight_layout()

# -------------------------------
# Save high-quality image
# -------------------------------
plt.savefig("roc_curve_ppt.png", dpi=300, bbox_inches="tight")

print("ROC curve saved as 'roc_curve_ppt.png'")
print(f"Average AUC: {avg_auc:.3f}")
