# Extract representative word usages from clusters
#Select sentence examples from each predicted cluster for LLM glossary generation

import pandas as pd


def mark_target(text, start, end):
    # highlight the target word in its original context
    start, end = int(start), int(end)
    return text[:start] + "[TARGET]" + text[start:end] + "[/TARGET]" + text[end:]


def sample_clusters(rows, predictions, max_samples=10, random_state=42):
    # verify prediction alignment
    if len(rows) != len(predictions):
        raise ValueError("Rows and predictions must have equal lengths")

    # retain only information needed for refinement
    data = rows[["word", "sentence_id", "text", "start", "end"]].copy()
    data["cluster"] = list(predictions)

    clusters = {}

    # group usages by lemma and predicted cluster
    for (word, cluster), group in data.groupby(["word", "cluster"]):

        # select reproducible random samples
        samples = group.sample(
            n=min(max_samples, len(group)),
            random_state=random_state
        )

        contexts = [
            mark_target(row.text, row.start, row.end)
            for row in samples.itertuples()
        ]

        clusters.setdefault(word, {})[cluster] = {
            "size": len(group),
            "examples": contexts
        }

    return clusters