from progression_memory.benchmarks.meme_factorial import pack, layouts, ARMS
from progression_memory.evaluation.retrieval import RetrievalDocument

def test_exact_budget():
    docs=[RetrievalDocument(id=str(i),text=t) for i,t in enumerate(["abc","oversized","de","f"])]
    context,chosen=pack(docs,6)
    assert context=="abc\nde"
    assert len(context)==6
    assert len(chosen)==2
    assert pack(docs,0)==("",[])

def test_factorial_routing():
    groups={k:[k] for k in ("raw","v2_current","v2_history","compact_current","compact_history","wiki_current","wiki_history")}
    a=layouts(groups,"What is my goal?")
    b=layouts(groups,"What was my previous goal?")
    assert set(a)==set(b)==set(ARMS)
    assert a["v2_compact_adaptive"]==groups["compact_current"]
    assert b["v2_compact_adaptive"]==groups["compact_history"]
    assert a["v2_verbose_adaptive"]==groups["v2_current"]
    assert b["wiki_adaptive"]==groups["wiki_history"]
    assert a["v2_compact_history"]==b["v2_compact_history"]
