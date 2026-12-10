
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Student dataset
hours = np.array([1, 2, 3, 4, 5, 6, 7, 8, 2, 3, 4, 5, 6, 7])
attendance = np.array([40, 48, 54, 62, 70, 78, 86, 94,
                       44, 56, 64, 74, 82, 90])

X = np.column_stack((hours, attendance))
y = np.array([-1, -1, -1, -1, 1, 1, 1, 1,
              -1, -1, -1, 1, 1, 1])

# features Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Draw SVM boundary and margins
def plot_svm(ax, model, title, labels):
    xx, yy = np.meshgrid(
        np.linspace(0, 9, 200),
        np.linspace(30, 102, 200)
    )

    grid = np.column_stack((xx.ravel(), yy.ravel()))
    grid_scaled = scaler.transform(grid)

    scores = model.decision_function(grid_scaled)
    scores = scores.reshape(xx.shape)

    # Decision boundary and margin lines
    ax.contour(xx, yy, scores,
               levels=[-1, 0, 1],
               colors="black",
               linestyles=["--", "-", "--"])

    # Data points
    ax.scatter(X[labels == -1, 0], X[labels == -1, 1],
               color="tomato", edgecolors="black", label="Fail")

    ax.scatter(X[labels == 1, 0], X[labels == 1, 1],
               color="seagreen", edgecolors="black", label="Pass")

    # Support vectors
    sv = X[model.support_]
    ax.scatter(sv[:, 0], sv[:, 1],
               s=150, facecolors="none",
               edgecolors="blue", linewidths=1.5,
               label="Support vectors")

    ax.set_title(title)
    ax.set_xlabel("Study Hours")
    ax.set_ylabel("Attendance (%)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)


# 1. Maximum Margin SVM
max_margin = SVC(kernel="linear", C=100000)
max_margin.fit(X_scaled, y)

# 2. Hard Margin approximation (large C)
hard_margin = SVC(kernel="linear", C=100000)
hard_margin.fit(X_scaled, y)

# 3. Soft Margin SVM with noisy label
y_noisy = y.copy()
y_noisy[4] = -1

soft_margin = SVC(kernel="linear", C=0.1)
soft_margin.fit(X_scaled, y_noisy)

# Plot all three
fig, axs = plt.subplots(1, 3, figsize=(15, 5))

plot_svm(axs[0], max_margin, "1. Maximum Margin", y)
plot_svm(axs[1], hard_margin, "2. Hard Margin", y)
plot_svm(axs[2], soft_margin, "3. Soft Margin", y_noisy)

plt.tight_layout()
plt.show()
