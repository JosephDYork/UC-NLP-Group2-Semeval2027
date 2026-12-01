# Apply and validate clustering decisions
# Convert Gemini's recommendations into actual cluster assignments

from llm_refinement.sampling import sample_clusters
from llm_refinement.prompts import build_refinement_prompt
from google.genai import errors
from httpx import TransportError


def build_merge_map(clusters, recommendations):
    # initialize each cluster with its original label
    mapping = {cluster: cluster for cluster in clusters}

    for group in recommendations["merge_groups"]:

        # reject invalid merge groups
        if not isinstance(group, list) or len(group) < 2:
            continue

        if not all(isinstance(c, str) and c in mapping for c in group):
            continue

        # identify current representatives
        representatives = {mapping[c] for c in group}
        representative = min(representatives)

        # merge clusters and handle overlapping groups
        for cluster in mapping:
            if mapping[cluster] in representatives:
                mapping[cluster] = representative

    return mapping


def refine_clusters(rows, predictions, client, max_samples=10):

    sampled = sample_clusters(
        rows, predictions, max_samples=max_samples
    )

    mapping = {}
    report = {}

    # refine each lemma independently
    for word, clusters in sampled.items():

        prompt = build_refinement_prompt(word, clusters)

        try:
            recommendations = client.generate(prompt)

            mapping.update(
                build_merge_map(clusters, recommendations)
            )

            report[word] = recommendations

        except (errors.APIError, TransportError, ValueError) as error:

            # preserve original clusters if refinement fails
            mapping.update({c: c for c in clusters})

            report[word] = {
                "status": "failed",
                "error": str(error),
                "glossary": {},
                "merge_groups": [],
                "split_candidates": []
            }

            print(f"Refinement failed for {word}")

    # preserve original prediction order
    refined = [mapping.get(label, label) for label in predictions]

    return refined, report