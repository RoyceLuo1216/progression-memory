from progression_memory.benchmarks.expanded_oracle import generate
from progression_memory.benchmarks.meme_evidence_retrieval import task_labelled_questions

def test_generated_scale_and_ids():
    eps=list(generate(1000))
    assert len({e["episode_id"] for e in eps})==1000
    assert sum(len(list(task_labelled_questions(e))) for e in eps)==10000

def test_references_only_use_visible_observations():
    for ep in generate(10):
        for _,cutoff,_,q in task_labelled_questions(ep):
            history=[]
            for session in ep["sessions"][:cutoff]:
                for fact in session["gold_facts"]:
                    assert fact["value"] in session["conversation"][fact["conveyed_in_turn"]]["content"]
                    if fact["entity"]==q["entity"][0]:history.append(fact["value"])
            assert q["answer"]==("; ".join(history) if q["task_type"]=="Tr" else history[-1])

def test_reproducible():
    assert list(generate(2))==list(generate(2))
