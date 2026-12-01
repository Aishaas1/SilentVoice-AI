"""Small, dependency-free metrics for the experiment screens."""

from collections import Counter


def summarize_matrix(matrix, labels):
    """Return accuracy, macro-F1, and a JSON-friendly confusion table."""
    total = sum(matrix.values())
    if not total:
        return {"accuracy": 0.0, "macro_f1": 0.0, "confusion": []}

    f1_scores = []
    confusion = []
    for expected in labels:
        true_positive = matrix[expected, expected]
        actual = sum(matrix.get((expected, guess), 0) for guess in labels) + matrix.get((expected, None), 0)
        predicted = sum(matrix.get((other, expected), 0) for other in labels)
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / actual if actual else 0.0
        f1_scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
        for guess in labels:
            count = matrix.get((expected, guess), 0)
            if count:
                confusion.append({"الفعلي": expected, "المتوقع": guess, "العدد": count})
        ambiguous = matrix.get((expected, None), 0)
        if ambiguous:
            confusion.append({"الفعلي": expected, "المتوقع": "ملتبس", "العدد": ambiguous})

    accuracy = sum(matrix.get((label, label), 0) for label in labels) / total
    return {"accuracy": accuracy, "macro_f1": sum(f1_scores) / len(labels), "confusion": confusion}
