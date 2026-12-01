
import hashlib
import pandas as pd

from llm_refinement.sampling import mark_target, sample_clusters
from llm_refinement.prompts import build_refinement_prompt
from llm_refinement.client import GeminiClient
from llm_refinement.refinement import build_merge_map, refine_clusters


# prepare sample swedish usages
rows = pd.DataFrame({
    "word": ["mus"] * 4,
    "sentence_id": [1, 2, 3, 4],
    "text": [
        "En mus åt ost.",
        "En mus sprang.",
        "Katten fångade en mus.",
        "Jag klickade med min mus."
    ],
    "start": [3, 3, 18, 21],
    "end": [6, 6, 21, 24]
})

predictions = ["mus:0", "mus:0", "mus:1", "mus:2"]
expected = ["mus:0", "mus:0", "mus:0", "mus:2"]

recommendations = {
    "glossary": {
        "mus:0": "Small rodent",
        "mus:1": "Small rodent",
        "mus:2": "Computer mouse"
    },
    "merge_groups": [["mus:0", "mus:1"]],
    "split_candidates": []
}


class MockClient:
    def generate(self, prompt):
        return recommendations


class FailingClient:
    def generate(self, prompt):
        raise ValueError("Simulated failure")


def main():
    # test target marking
    assert mark_target("En mus åt ost.", 3, 6) == (
        "En [TARGET]mus[/TARGET] åt ost."
    )
    print("[PASS] 1. Target marking")

    # test cluster sampling
    clusters = sample_clusters(rows, predictions)["mus"]
    assert len(clusters) == 3
    assert [clusters[c]["size"] for c in sorted(clusters)] == [2, 1, 1]
    print("[PASS] 2. Cluster sampling")

    # test prompt generation
    prompt = build_refinement_prompt("mus", clusters)
    assert all(c in prompt for c in clusters)
    assert "[TARGET]mus[/TARGET]" in prompt
    assert "merge_groups" in prompt
    assert "split_candidates" in prompt
    print("[PASS] 3. Prompt generation")

    # test merge mapping
    mapping = build_merge_map(clusters, recommendations)
    assert [mapping[c] for c in predictions] == expected
    print("[PASS] 4. Merge mapping")

    # test mock refinement
    refined, _ = refine_clusters(rows, predictions, MockClient())
    assert refined == expected
    print("[PASS] 5. Mock refinement")

    # test failure handling
    fallback, report = refine_clusters(
        rows, predictions, FailingClient()
    )
    assert fallback == predictions
    assert report["mus"]["status"] == "failed"
    print("[PASS] 6. Failure handling")

    # test live gemini response
    client = GeminiClient()
    key = hashlib.sha256(
        (client.model + ":" + prompt).encode("utf-8")
    ).hexdigest()
    cache_file = client.cache_dir / f"{key}.json"
    cache_file.unlink(missing_ok=True)

    response = client.generate(prompt)
    assert isinstance(response["glossary"], dict)
    assert isinstance(response["merge_groups"], list)
    assert isinstance(response["split_candidates"], list)
    print("[PASS] 7. Live Gemini API")

    # test response caching
    assert cache_file.exists()
    assert client.generate(prompt) == response
    print("[PASS] 8. Response caching")

    # test complete refinement pipeline
    refined, report = refine_clusters(rows, predictions, client)
    assert report["mus"].get("status") != "failed"
    assert refined == expected
    print("[PASS] 9. Complete refinement pipeline")

    print("\nOriginal:", predictions)
    print("Refined: ", refined)
    print("\nALL 9 TESTS PASSED")


if __name__ == "__main__":
    main()
