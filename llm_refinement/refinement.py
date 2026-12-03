from concurrent.futures import ThreadPoolExecutor
import httpx
import numpy as np
from sklearn.preprocessing import normalize
from tqdm import tqdm

from llm_refinement.client import MERGE_FIELDS
from llm_refinement.sampling import sample_clusters
from llm_refinement.prompts import build_refinement_prompt, build_split_prompt
from models.correlation import fit_correlation_labels

SPLIT_FIELDS = {"glossary": dict, "split_candidates": list}


def build_merge_map(clusters, recommendations):
    mapping = {cluster: cluster for cluster in clusters}

    for group in recommendations["merge_groups"]:
        if not isinstance(group, list) or len(group) < 2:
            continue

        if not all(isinstance(c, str) and c in mapping for c in group):
            continue

        representatives = {mapping[c] for c in group}
        representative = min(representatives)
        for cluster in mapping:
            if mapping[cluster] in representatives:
                mapping[cluster] = representative

    return mapping


def ask(word, prompt, client, required):
    try:
        return client.generate(prompt, required)

    except (httpx.HTTPError, ValueError, KeyError) as error:
        print(f"Refinement failed for {word}: {error}")
        return {"status": "failed", "error": str(error), **{k: t() for k, t in required.items()}}


def ask_all(prompts, client, required, workers):
    with ThreadPoolExecutor(workers) as pool:
        futures = {
            word: pool.submit(ask, word, prompt, client, required)
            for word, prompt in prompts.items()
        }
        return {
            word: future.result()
            for word, future in tqdm(futures.items(), desc="refining", disable=workers == 1)
        }


def refine_clusters(rows, predictions, client, max_samples=10, language="Swedish", workers=1):
    sampled = sample_clusters(rows, predictions, max_samples=max_samples)
    prompts = {
        word: build_refinement_prompt(word, clusters, language)
        for word, clusters in sampled.items() if len(clusters) > 1
    }

    mapping = {}
    report = ask_all(prompts, client, MERGE_FIELDS, workers)
    for word, clusters in sampled.items():
        mapping.update(build_merge_map(clusters, report.get(word, {"merge_groups": []})))

    refined = [mapping.get(label, label) for label in predictions]

    return refined, report


def detect_splits(rows, predictions, client, max_samples=10, language="Swedish", workers=1):
    sampled = sample_clusters(rows, predictions, max_samples=max_samples)
    prompts = {
        word: build_split_prompt(word, clusters, language)
        for word, clusters in sampled.items()
        if any(c["size"] >= 2 for c in clusters.values())
    }

    report = ask_all(prompts, client, SPLIT_FIELDS, workers)
    flagged = {
        cluster
        for word, recommendations in report.items()
        for cluster in recommendations["split_candidates"]
        if isinstance(cluster, str) and sampled[word].get(cluster, {}).get("size", 0) >= 2
    }

    return flagged, report


def split_clusters(rows, predictions, flagged, vectors, threshold, s=10, seed=42):
    predictions = np.asarray(predictions, dtype=object)
    refined = predictions.copy()
    index = rows.index.to_numpy()

    for cluster in flagged:
        positions = np.flatnonzero(predictions == cluster)
        labels = fit_correlation_labels(
            normalize(np.asarray(vectors[index[positions]], dtype=np.float32)),
            threshold, None, s, seed,
        )
        if labels.max() > 0:
            refined[positions] = [f"{cluster}.{label}" for label in labels]

    return refined.tolist()
