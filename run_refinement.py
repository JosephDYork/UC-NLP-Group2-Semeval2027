# This is our main experimental script. It connects correlation clustering model with our LLM refinement module and compares their performance.

import argparse
import json
from pathlib import Path

import pandas as pd

from build_datasets import (
    load_dataset,
    build_synthetic_splits,
    subsample_splits,
    synthetic_gold_by_sentence,
)
from experiment import build_model, load_vectors
from evaluations import score_b3f1_by_word, score_jsd_spearman
from models import MODELS
from main import CONFIGS

from llm_refinement.client import GeminiClient
from llm_refinement.refinement import refine_clusters


def evaluate_1a(model, fit_rows, test_rows, gold, client):
    # train the original clustering model
    model.fit(fit_rows)

    # generate original predictions
    fit_predictions = model.predict(fit_rows)
    original = model.predict(test_rows)

    # derive semantic refinements from training contexts
    refined_fit, report = refine_clusters(
        fit_rows, fit_predictions, client
    )

    # transfer the learned merge mapping to test predictions
    mapping = dict(zip(fit_predictions, refined_fit))
    refined = [mapping.get(label, label) for label in original]

    # evaluate original and refined predictions
    baseline = score_b3f1_by_word(test_rows, original, gold)
    improved = score_b3f1_by_word(test_rows, refined, gold)

    return {
        "baseline_f1": float(baseline.f1.mean()),
        "refined_f1": float(improved.f1.mean()),
        "delta_f1": float(improved.f1.mean() - baseline.f1.mean()),
    }, report


def evaluate_1b(model, all_rows, gold, client):
    # cluster usages across all time periods
    original = model.fit(all_rows).predict(all_rows)

    # refine the predicted sense clusters
    refined, report = refine_clusters(
        all_rows, original, client
    )

    # evaluate semantic change detection
    baseline = score_jsd_spearman(all_rows, original, gold)
    improved = score_jsd_spearman(all_rows, refined, gold)

    return {
        "baseline_spearman": baseline,
        "refined_spearman": improved,
        "delta_spearman": improved - baseline,
    }, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-words", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()

    # verify embedding availability
    embedding_path = Path("embeddings/xl_durel_embeddings.npy")

    if not embedding_path.exists():
        raise FileNotFoundError(
            f"Missing embeddings: {embedding_path}"
        )

    # load and split the synthetic dataset
    rows = load_dataset()
    splits = build_synthetic_splits(rows=rows)

    if args.n_words:
        splits = subsample_splits(splits, args.n_words)

    gold = synthetic_gold_by_sentence(
        pd.concat(splits.values())
    )

    # retain contextual information without gold labels
    columns = [
        "word", "sentence_id", "period_label",
        "text", "start", "end"
    ]

    splits = {
        name: split[columns]
        for name, split in splits.items()
    }

    fit_rows = pd.concat([
        splits["train"], splits["validation"]
    ])

    test_rows = splits["test"]
    all_rows = pd.concat(splits.values())

    # reuse the original correlation configuration
    config = next(
        c for c in CONFIGS if c.model == "correlation"
    )

    vectors = load_vectors(
        config.features, config.reducer,
        fit_rows, all_rows
    )

    if len(vectors) != len(rows):
        raise ValueError("Embedding and dataset sizes differ")

    def create_model():
        return build_model(
            MODELS[config.model],
            config.params,
            vectors,
            config.reducer,
            n_jobs=args.jobs
        )

    client = GeminiClient()

    print("\n=== SUBTASK 1A ===")
    results_1a, report_1a = evaluate_1a(
        create_model(), fit_rows, test_rows, gold, client
    )
    print(json.dumps(results_1a, indent=2))

    print("\n=== SUBTASK 1B ===")
    results_1b, report_1b = evaluate_1b(
        create_model(), all_rows, gold, client
    )
    print(json.dumps(results_1b, indent=2))

    # save evaluation results and semantic reports
    output = {
        "model": client.model,
        "n_words": int(all_rows.word.nunique()),
        "subtask_1a": results_1a,
        "subtask_1b": results_1b,
        "report_1a": report_1a,
        "report_1b": report_1b,
        "failed_lemmas_1a": [
            word for word, report in report_1a.items()
            if report.get("status") == "failed"
        ],
        "failed_lemmas_1b": [
            word for word, report in report_1b.items()
            if report.get("status") == "failed"
        ]
    }

    output_path = Path("results/llm_refinement_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
