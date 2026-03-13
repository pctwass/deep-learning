import matplotlib.pyplot as plt
from torchmetrics.classification import MultilabelConfusionMatrix


def plot_multilabel_confusion_matrix(
        confusion_matrix : MultilabelConfusionMatrix, 
        label_names : list[str],
        figure_shape : tuple[int,int] = (2,2)
    ):
    """
    cm_metric_output: output of MultilabelConfusionMatrix(num_labels=L)
                      shape = (L, 2, 2)
    label_names: list of strings of length L
    """

    num_labels = len(label_names)
    n_rows, n_cols = figure_shape

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(10, 10))
    axes = axes.flatten()

    for idx, label in enumerate(label_names):
        confusion_matrix_label = confusion_matrix[idx].cpu().numpy()  # shape (2, 2)

        ax = axes[idx]
        image = ax.imshow(confusion_matrix_label, cmap="Blues")

        # Title with label name
        ax.set_title(label)

        # Axis labels
        ax.set_xlabel("Prediction")
        ax.set_ylabel("True")

        # Tick labels
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Negative", "Positive"])
        ax.set_yticklabels(["Negative", "Positive"])

        # Annotate cells
        for r in range(2):
            for c in range(2):
                ax.text(c, r, confusion_matrix_label[r, c], ha="center", va="center", color="black")

    # Hide unused subplots (e.g., only 3 labels)
    for subplot_idx in range(num_labels, n_rows * n_cols):
        fig.delaxes(axes[subplot_idx])

    plt.tight_layout()
    plt.show()
    plt.clf()
    plt.close()
