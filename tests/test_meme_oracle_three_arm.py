from progression_memory.benchmarks.meme_oracle_three_arm import pack, layouts, summarize
from progression_memory.evaluation.retrieval import RetrievalDocument


def test_budget_includes_separator():
    docs = [RetrievalDocument(id=str(i), text=t) for i,t in enumerate(["abc","too long","de"])]
    assert pack(docs, 6)[0] == "abc\nde"
    assert pack(docs, 2)[0] == "de"


def test_adaptive_views_match():
    groups = {k:[k] for k in ("raw","v2_current","v2_history","compact_current","compact_history","wiki_current","wiki_history")}
    for question, view in [("What is my goal?", "current"), ("What was my previous goal?", "history")]:
        arms = layouts(groups, question)
        assert arms["raw_dense"] == groups["raw"]
        assert arms["wiki_adaptive"] == groups["wiki_"+view]
        assert arms["v2_compact_adaptive"] == groups["compact_"+view]


def test_missing_metric_not_zero():
    rows = [
        {"budget":400,"arm":"raw_dense","task":"Abs"},
        {"budget":400,"arm":"raw_dense","task":"Tr","all_values":0},
        {"budget":400,"arm":"raw_dense","task":"Tr","all_values":1},
    ]
    summary = summarize(rows)
    assert len(summary) == 2
    assert all(r["n"] == 2 and r["mean"] == .5 for r in summary)
