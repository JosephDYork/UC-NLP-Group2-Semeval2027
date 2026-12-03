import quiet  # noqa: F401
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_embeddings import embeddings_path
from build_datasets import (
    build_synthetic_splits,
    build_train,
    gold_by_sentence,
    load_dataset,
    synthetic_gold_by_sentence,
)
from evaluations import (
    N_BOOTSTRAP,
    BOOTSTRAP_SEED,
    as_label_set,
    bootstrap_ci,
    consecutive_jsd,
    gold_jsd,
    score_b3f1_by_word,
    score_jsd_spearman,
    sense_counts,
    spearman_1b,
)
from experiment import build_model
from llm_refinement.client import OpenRouterClient
from llm_refinement.refinement import detect_splits, refine_clusters, split_clusters
from main import CONFIGS, SWEDISH_ROOT
from models import MODELS

OUT = Path("results/llm_refinement")
LANGUAGES = {"en": "English", "sv": "Swedish"}
CHAMPION = next(c for c in CONFIGS if c.model == "correlation")


def champion_predictions(name, fit_rows, eval_rows, vectors):
    # fit the champion once and cache its predictions in OUT
    path = OUT / f"{name}.parquet"
    if not path.exists():
        model = build_model(MODELS[CHAMPION.model], CHAMPION.params, vectors, CHAMPION.reducer, n_jobs=-1)
        predictions = model.fit(fit_rows).predict(eval_rows)
        OUT.mkdir(parents=True, exist_ok=True)
        eval_rows[["word", "sentence_id", "period_label"]].assign(prediction=predictions).to_parquet(path)
    return pd.read_parquet(path)


def load(language, all_rows=False):
    if language == "en":
        rows = load_dataset()
        gold = synthetic_gold_by_sentence(rows)
        splits = build_synthetic_splits(rows=rows)
        vectors = np.load(embeddings_path(CHAMPION.features), mmap_mode="r")
        if all_rows:
            # subtask 1b: clustered on every English usage, as for the 0.334 headline
            every = pd.concat(splits.values())
            predictions = champion_predictions("en_allrows_final", every, every, vectors)
        else:
            fit = pd.concat([splits["train"], splits["validation"]])
            predictions = champion_predictions("en_final", fit, splits["test"], vectors)
    else:
        rows, gold = build_train(), gold_by_sentence()
        vectors = np.load(embeddings_path(CHAMPION.features, SWEDISH_ROOT), mmap_mode="r")
        predictions = champion_predictions("sv_final", rows, rows, vectors)
    return predictions.join(rows.loc[predictions.index, ["text", "start", "end"]]), gold


def count_mode(rows, predictions, gold):
    clusters = pd.Series(predictions, index=rows.index).groupby(rows.word).nunique()
    senses = rows.sentence_id.map(lambda s: as_label_set(gold[s])).groupby(rows.word).agg(lambda x: len(set().union(*x)))
    return np.sign(clusters - senses).map({-1: "under", 0: "exact", 1: "over"}), clusters


def detection_quality(rows, predictions, flagged, gold):
    senses = rows.sentence_id.map(lambda s: as_label_set(gold[s]))
    clusters = []
    for cluster, members in senses.groupby(np.asarray(predictions, dtype=object)):
        if len(members) < 2:
            continue
        counts = pd.Series([sense for labels in members for sense in labels]).value_counts()
        clusters.append({
            "flagged": cluster in flagged,
            "purity": counts.iloc[0] / len(members),
            "gold_senses": len(counts),
        })
    return pd.DataFrame(clusters).groupby("flagged").agg(
        clusters=("purity", "size"), purity=("purity", "mean"), gold_senses=("gold_senses", "mean")
    ).to_dict(orient="index")


def jsd_items(rows, predictions, gold):
    items = pd.DataFrame({"gold": gold_jsd(rows, gold)})
    items["predicted"] = items.index.map(consecutive_jsd(sense_counts(rows, predictions)))
    items["word"] = items.index.str.rsplit("_", n=2).str[0]
    return items


def spearman_delta_ci(rows, base, refined, gold, n=N_BOOTSTRAP, level=0.95):
    before, after = jsd_items(rows, base, gold), jsd_items(rows, refined, gold)
    positions = list(before.groupby("word").indices.values())
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    deltas = []
    for _ in range(n):
        sample = np.concatenate([positions[i] for i in rng.integers(0, len(positions), len(positions))])
        keys = range(len(sample))
        gold_jsd_sample = dict(zip(keys, before.gold.to_numpy()[sample]))
        deltas.append(
            spearman_1b(gold_jsd_sample, dict(zip(keys, after.predicted.to_numpy()[sample])))
            - spearman_1b(gold_jsd_sample, dict(zip(keys, before.predicted.to_numpy()[sample])))
        )
    tail = (1 - level) / 2 * 100
    return [float(x) for x in np.percentile(deltas, [tail, 100 - tail])], len(before)


def evaluate(rows, base, refined, gold):
    before = score_b3f1_by_word(rows, base, gold)
    after = score_b3f1_by_word(rows, refined, gold)
    mode, base_clusters = count_mode(rows, base, gold)
    refined_clusters = pd.Series(refined, index=rows.index).groupby(rows.word).nunique()
    words = before.join(after, lsuffix="_base", rsuffix="_refined")
    words["mode"], words["clusters_base"], words["clusters_refined"] = mode, base_clusters, refined_clusters
    words["delta_f1"] = words.f1_refined - words.f1_base
    low, high = bootstrap_ci(after.f1.to_dict(), before.f1.to_dict())
    summary = {
        "words": len(words),
        "words_changed": int((words.clusters_refined < words.clusters_base).sum()),
        "f1_base": before.f1.mean(),
        "f1_refined": after.f1.mean(),
        "delta_f1": after.f1.mean() - before.f1.mean(),
        "delta_f1_95ci": [low, high],
        "precision": [before.precision.mean(), after.precision.mean()],
        "recall": [before.recall.mean(), after.recall.mean()],
        "clusters_per_word": [base_clusters.mean(), refined_clusters.mean()],
        "jsd_spearman": [score_jsd_spearman(rows, base, gold), score_jsd_spearman(rows, refined, gold)],
        "jsd_spearman_delta_95ci": None,
        "by_mode": words.groupby("mode").agg(
            words=("f1_base", "size"),
            changed=("clusters_refined", lambda c: int((c < words.clusters_base[c.index]).sum())),
            f1_base=("f1_base", "mean"),
            f1_refined=("f1_refined", "mean"),
            delta_f1=("delta_f1", "mean"),
        ).to_dict(orient="index"),
    }
    return summary, words


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--languages", nargs="+", choices=list(LANGUAGES), default=list(LANGUAGES))
    parser.add_argument("--n-words", type=int, default=0, help="random subset of words (0 = all)")
    parser.add_argument("--model", default="~deepseek/deepseek-v4-flash-latest")
    parser.add_argument("--reasoning", action="store_true", help="use the model's default reasoning (slow, ~20x cost)")
    parser.add_argument("--max-samples", type=int, default=10)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--all-rows", action="store_true",
        help="English: refine the champion clustered on all rows (subtask 1b) instead of the test split",
    )
    parser.add_argument(
        "--split-thresholds", nargs="*", type=float, default=[],
        help="re-cluster LLM-flagged clusters at these thresholds, then merge (default: merge only)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    client = OpenRouterClient(args.model, None if args.reasoning else {"enabled": False})
    OUT.mkdir(parents=True, exist_ok=True)
    tag = ("allrows_" if args.all_rows else "") + (f"n{args.n_words}" if args.n_words else "all") + ("_reasoning" if args.reasoning else "")
    results = {"model": args.model, "reasoning": args.reasoning, "max_samples": args.max_samples}

    for language in args.languages:
        rows, gold = load(language, args.all_rows)
        if args.n_words:
            words = pd.Series(rows.word.unique())
            words = words.sample(min(args.n_words, len(words)), random_state=2027)
            rows = rows[rows.word.isin(words)]
        base = rows.prediction.tolist()
        settings = (args.max_samples, LANGUAGES[language], args.workers)
        stages, reports = {}, {}
        stages["merge"], reports["merge"] = refine_clusters(rows, base, client, *settings)

        if args.split_thresholds:
            flagged, reports["split"] = detect_splits(rows, base, client, *settings)
            results[f"{language}_detection"] = detection_quality(rows, base, flagged, gold)
            print(f"\n{LANGUAGES[language]} detection: {results[f'{language}_detection']}")
            vectors = np.load(
                embeddings_path("xl_durel", SWEDISH_ROOT if language == "sv" else None), mmap_mode="r"
            )
            for threshold in args.split_thresholds:
                split = split_clusters(rows, base, flagged, vectors, threshold)
                stages[f"split{threshold}"] = split
                name = f"split{threshold}+merge"
                stages[name], reports[name] = refine_clusters(rows, split, client, *settings)

        for stage, refined in stages.items():
            summary, words = evaluate(rows, base, refined, gold)
            if args.all_rows or language == "sv":
                summary["jsd_spearman_delta_95ci"], summary["jsd_items"] = spearman_delta_ci(rows, base, refined, gold)

            report = reports.get(stage, {})
            summary["failed"] = [w for w, r in report.items() if r.get("status") == "failed"]
            results[f"{language}_{stage}"] = summary
            words.to_csv(OUT / f"{language}_{tag}_{stage}_words.csv")
            print(f"\n=== {LANGUAGES[language]}: {stage} ===\n{json.dumps(summary, indent=2, default=float)}")

        for stage, report in reports.items():
            (OUT / f"{language}_{tag}_{stage}_report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2)
            )

    results["usage"] = client.usage
    (OUT / f"summary_{tag}.json").write_text(json.dumps(results, indent=2, default=float))
    print(f"\nusage: {client.usage}")


if __name__ == "__main__":
    main()
