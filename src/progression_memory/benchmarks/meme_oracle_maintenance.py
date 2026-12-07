"""Oracle update microbenchmark, not autonomous writer or durable storage cost."""
import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from huggingface_hub import hf_hub_download
from progression_memory.benchmarks.meme_v2_oracle_wiki import history_from_sessions, oracle_engine
from progression_memory.benchmarks.meme_evidence_retrieval import MODEL_REPO, REVISION

def wiki_update(facts):
    state=defaultdict(list)
    for f in facts:
        history=state[f["entity"]]
        if not history or history[-1]!=f["value"]:
            history.append(f["value"])
    return state

def measure(episodes, repeats=3):
    rows=[]
    for ep in episodes:
        facts=history_from_sessions(ep)
        for arm, fn in (
            ("wiki_adaptive",lambda:wiki_update(facts)),
            ("v2_compact_adaptive",lambda:oracle_engine(facts,ep["episode_id"],include_history=True)),
            ("raw_dense",lambda:[f["text"] for f in facts]),
        ):
            durations=[]
            for _ in range(repeats):
                start=time.perf_counter()
                result=fn()
                durations.append(time.perf_counter()-start)
                del result
            rows.append({"episode":str(ep["episode_id"]),"arm":arm,"annotated_updates":len(facts),"seconds":statistics.median(durations)})
    summary={}
    for arm in sorted({r["arm"] for r in rows}):
        sel=[r for r in rows if r["arm"]==arm]
        total=sum(r["seconds"] for r in sel)
        n=sum(r["annotated_updates"] for r in sel)
        summary[arm]={"seconds":total,"updates":n,"ms_per_update":1000*total/n if n else None}
    return {"protocol":"oracle-maintenance-v1","dataset_revision":REVISION,"repeats":repeats,"summary":summary,"rows":rows,
            "limitations":["Wiki incremental dictionary versus production V2 scripted pipeline, including proposal construction. Raw arm is annotated-text append only, not full raw RAG indexing.","No LLM extraction, embedding update, durable storage or network costs measured. This is not an end-to-end maintenance cost comparison."]}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",required=True)
    a=p.parse_args()
    path=hf_hub_download(repo_id=MODEL_REPO,repo_type="dataset",filename="meme_nofiller.json",revision=REVISION)
    report=measure(json.loads(Path(path).read_text()))
    dest=Path(a.output);dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(report,indent=2))
    print(json.dumps(report["summary"],indent=2))

if __name__=="__main__":main()
