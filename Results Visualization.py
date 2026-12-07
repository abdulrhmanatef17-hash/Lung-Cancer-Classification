from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# Configuration
# ==========================================

BASE_PATH = Path(__file__).resolve().parent

RESULTS_PATH = BASE_PATH / "Results"

FIGURES_PATH = RESULTS_PATH / "Figures"

FIGURES_PATH.mkdir(parents=True, exist_ok=True)

DPI = 300

MODEL_NAMES = [
    "ResNet50 + FC",
    "GoogLeNet + FC",
    "ResNet50 + SVM",
    "GoogLeNet + SVM"
]

CLASS_NAMES = [
    "Adenocarcinoma",
    "Normal",
    "Squamous Cell"
]

COLORS = [
    "#2563EB",
    "#0D9488",
    "#7C3AED",
    "#16A34A"
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 16,
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False
})


# ==========================================
# Load Final Comparison
# ==========================================

def load_results():

    results = pd.read_csv(
        RESULTS_PATH /
        "Final Models Comparison.csv"
    )

    results = results.set_index("Model")

    results = results.loc[MODEL_NAMES]

    return results.reset_index()


# ==========================================
# Save Figure
# ==========================================

def save_figure(fig, filename):

    path = FIGURES_PATH / filename

    fig.savefig(
        path,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"Saved: {filename}")


# ==========================================
# Generic Bar Chart
# ==========================================

def bar_chart(
        results,
        column,
        title,
        ylabel,
        filename,
        suffix="",
        decimals=2,
        percentage=False
):

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    values = results[column].to_numpy()

    bars = ax.bar(
        MODEL_NAMES,
        values,
        color=COLORS,
        width=0.6
    )

    ax.set_title(
        title,
        fontweight="bold",
        pad=20
    )

    ax.set_ylabel(ylabel)

    ax.grid(
        axis="y",
        alpha=0.2
    )

    ax.set_axisbelow(True)

    if percentage:

        ax.set_ylim(0, 110)

    else:

        ax.set_ylim(
            0,
            max(values) * 1.20
        )

    ax.bar_label(
        bars,
        labels=[
            f"{value:.{decimals}f}{suffix}"
            for value in values
        ],
        padding=6,
        fontweight="bold"
    )

    fig.tight_layout()

    save_figure(
        fig,
        filename
    )


# ==========================================
# Figure 1: Accuracy Comparison
# ==========================================

def plot_accuracy(results):

    bar_chart(
        results=results,
        column="Test Accuracy",
        title="Test Accuracy Comparison",
        ylabel="Accuracy (%)",
        filename="01 Accuracy Comparison.png",
        suffix="%",
        percentage=True
    )


# ==========================================
# Figure 2: Performance Metrics
# ==========================================

def plot_metrics(results):

    metrics = [
        "Macro Precision",
        "Macro Recall",
        "Macro F1-Score"
    ]

    x = np.arange(len(MODEL_NAMES))

    width = 0.23

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    metric_colors = [
        "#2563EB",
        "#F59E0B",
        "#16A34A"
    ]

    for index, metric in enumerate(metrics):

        values = results[metric].to_numpy()

        bars = ax.bar(
            x + (index - 1) * width,
            values,
            width,
            label=metric,
            color=metric_colors[index]
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=3,
            fontsize=9
        )

    ax.set_title(
        "Classification Performance Comparison",
        fontweight="bold",
        pad=20
    )

    ax.set_ylabel("Score (%)")

    ax.set_xticks(x)

    ax.set_xticklabels(MODEL_NAMES)

    ax.set_ylim(0, 115)

    ax.legend(
        loc="upper center",
        ncol=3
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    ax.set_axisbelow(True)

    fig.tight_layout()

    save_figure(
        fig,
        "02 Performance Metrics.png"
    )


# ==========================================
# Load Confusion Matrix
# ==========================================

def load_confusion_matrix(model_name):

    filenames = {

        "ResNet50 + FC":
            "ResNet50 Confusion Matrix.csv",

        "GoogLeNet + FC":
            "GoogLeNet Confusion Matrix.csv",

        "ResNet50 + SVM":
            "ResNet50 SVM Confusion Matrix.csv",

        "GoogLeNet + SVM":
            "GoogLeNet SVM Confusion Matrix.csv"

    }

    matrix = pd.read_csv(
        RESULTS_PATH / filenames[model_name],
        index_col=0
    ).to_numpy(dtype=int)

    if matrix.shape != (3, 3):

        raise ValueError(
            f"Invalid matrix for {model_name}"
        )

    return matrix


# ==========================================
# Figure 3: Four Confusion Matrices
# ==========================================

def plot_confusion_matrices():

    matrices = [
        load_confusion_matrix(name)
        for name in MODEL_NAMES
    ]

    vmax = max(
        matrix.max()
        for matrix in matrices
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 11),
        layout="constrained"
    )

    for ax, model_name, matrix in zip(
            axes.flat,
            MODEL_NAMES,
            matrices
    ):

        image = ax.imshow(
            matrix,
            cmap="Blues",
            vmin=0,
            vmax=vmax
        )

        for i in range(3):

            for j in range(3):

                value = matrix[i, j]

                ax.text(
                    j,
                    i,
                    str(value),
                    ha="center",
                    va="center",
                    fontsize=15,
                    fontweight="bold",
                    color=(
                        "white"
                        if value > vmax / 2
                        else "black"
                    )
                )

        ax.set_xticks(range(3))

        ax.set_yticks(range(3))

        ax.set_xticklabels(
            CLASS_NAMES,
            rotation=20,
            ha="right",
            fontsize=9
        )

        ax.set_yticklabels(
            CLASS_NAMES,
            fontsize=9
        )

        ax.set_xlabel("Predicted Class")

        ax.set_ylabel("Actual Class")

        accuracy = (
            np.trace(matrix) /
            matrix.sum()
        ) * 100

        ax.set_title(
            f"{model_name}\n"
            f"Accuracy: {accuracy:.2f}%",
            fontweight="bold"
        )

    fig.suptitle(
        "Confusion Matrices Comparison",
        fontsize=20,
        fontweight="bold"
    )

    fig.colorbar(
        image,
        ax=axes.ravel().tolist(),
        shrink=0.75,
        label="Number of Images"
    )

    save_figure(
        fig,
        "03 Confusion Matrices.png"
    )


# ==========================================
# Figure 4: Model Size
# ==========================================

def plot_model_size(results):

    bar_chart(
        results=results,
        column="Total Model Size MiB",
        title="Total Model Size Comparison",
        ylabel="Model Size (MiB)",
        filename="04 Model Size Comparison.png",
        suffix=" MiB"
    )


# ==========================================
# Figure 5: Inference Time
# ==========================================

def plot_inference_time(results):

    bar_chart(
        results=results,
        column="Inference Time ms/image",
        title="Full Pipeline Inference Time",
        ylabel="Milliseconds per Image",
        filename="05 Inference Time Comparison.png",
        suffix=" ms",
        decimals=3
    )


# ==========================================
# Figure 6: Training Time
# ==========================================

def plot_training_time(results):

    bar_chart(
        results=results,
        column="Classifier Training Time Minutes",
        title="Classifier Training Time Comparison",
        ylabel="Training Time (Minutes)",
        filename="06 Training Time Comparison.png",
        suffix=" min"
    )


# ==========================================
# Figure 7: FC vs SVM
# ==========================================

def plot_classifier_comparison(results):

    indexed = results.set_index("Model")

    fc_values = [
        indexed.loc[
            "ResNet50 + FC",
            "Test Accuracy"
        ],

        indexed.loc[
            "GoogLeNet + FC",
            "Test Accuracy"
        ]
    ]

    svm_values = [
        indexed.loc[
            "ResNet50 + SVM",
            "Test Accuracy"
        ],

        indexed.loc[
            "GoogLeNet + SVM",
            "Test Accuracy"
        ]
    ]

    x = np.arange(2)

    width = 0.30

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    fc_bars = ax.bar(
        x - width / 2,
        fc_values,
        width,
        label="FC Classifier",
        color="#2563EB"
    )

    svm_bars = ax.bar(
        x + width / 2,
        svm_values,
        width,
        label="SVM Classifier",
        color="#16A34A"
    )

    ax.bar_label(
        fc_bars,
        fmt="%.2f%%",
        padding=5
    )

    ax.bar_label(
        svm_bars,
        fmt="%.2f%%",
        padding=5
    )

    ax.set_xticks(x)

    ax.set_xticklabels([
        "ResNet50",
        "GoogLeNet"
    ])

    ax.set_ylim(0, 115)

    ax.set_ylabel("Test Accuracy (%)")

    ax.set_title(
        "FC vs SVM Classification",
        fontweight="bold",
        pad=20
    )

    ax.legend(
        loc="upper center",
        ncol=2
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    ax.set_axisbelow(True)

    fig.tight_layout()

    save_figure(
        fig,
        "07 FC vs SVM Comparison.png"
    )


# ==========================================
# Figure 8: CNN Training Curves
# ==========================================

def plot_training_curves():

    for model_name in [
        "ResNet50",
        "GoogLeNet"
    ]:

        history = pd.read_csv(
            RESULTS_PATH /
            f"{model_name} History.csv"
        )

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(13, 5)
        )

        epochs = history["Epoch"]

        # Accuracy Curves

        axes[0].plot(
            epochs,
            history["Train Accuracy"],
            label="Training Accuracy",
            color="#2563EB",
            linewidth=2
        )

        axes[0].plot(
            epochs,
            history["Validation Accuracy"],
            label="Validation Accuracy",
            color="#16A34A",
            linewidth=2
        )

        axes[0].set_title("Accuracy")

        axes[0].set_xlabel("Epoch")

        axes[0].set_ylabel("Accuracy (%)")

        axes[0].legend()

        axes[0].grid(alpha=0.2)

        # Loss Curves

        axes[1].plot(
            epochs,
            history["Train Loss"],
            label="Training Loss",
            color="#2563EB",
            linewidth=2
        )

        axes[1].plot(
            epochs,
            history["Validation Loss"],
            label="Validation Loss",
            color="#DC2626",
            linewidth=2
        )

        axes[1].set_title("Loss")

        axes[1].set_xlabel("Epoch")

        axes[1].set_ylabel("Cross-Entropy Loss")

        axes[1].legend()

        axes[1].grid(alpha=0.2)

        fig.suptitle(
            f"{model_name} + FC Training History",
            fontsize=18,
            fontweight="bold"
        )

        fig.tight_layout()

        save_figure(
            fig,
            f"08 {model_name} Training Curves.png"
        )


# ==========================================
# Main Program
# ==========================================

def main():

    print("=" * 60)

    print("LUNG CANCER AI")

    print("FINAL RESULTS VISUALIZATION")

    print("=" * 60)

    results = load_results()

    plot_accuracy(results)

    plot_metrics(results)

    plot_confusion_matrices()

    plot_model_size(results)

    plot_inference_time(results)

    plot_training_time(results)

    plot_classifier_comparison(results)

    plot_training_curves()

    print("\n" + "=" * 60)

    print("Visualization Completed Successfully!")

    print("Generated Figures: 9")

    print(f"Output Directory: {FIGURES_PATH}")

    print("=" * 60)


if __name__ == "__main__":

    main()