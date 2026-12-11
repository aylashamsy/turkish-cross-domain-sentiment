from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


def calculate_metrics(y_true, y_pred):

    return {
        "Accuracy": accuracy_score(y_true, y_pred),

        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),

        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),

        "F1-score": f1_score(
            y_true, y_pred, zero_division=0
        ),

        "Macro Precision": precision_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "Macro Recall": recall_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "Macro F1": f1_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        )
    }