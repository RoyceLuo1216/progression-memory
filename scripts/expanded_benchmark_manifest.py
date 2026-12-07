"""Build a pinned inventory of benchmark data; no claim of evaluated coverage."""
import json
from pathlib import Path
from huggingface_hub import HfApi,hf_hub_download
from progression_memory.benchmarks.meme_evidence_retrieval import MODEL_REPO,REVISION,task_labelled_questions
from progression_memory.benchmarks.lifebench_evidence_retrieval import REPO,SHA,load

def main():
    api=HfApi()
    eps=json.loads(Path(hf_hub_download(MODEL_REPO,"meme_nofiller.json",repo_type="dataset",revision=REVISION)).read_text())
    rows=[]
    for ep in eps:
        rows.append({"dataset":"MEME","history":str(ep["episode_id"]),"questions":sum(bool(q.get("question")) for _,_,_,q in task_labelled_questions(ep)),"revision":REVISION})
    files=api.list_repo_files(REPO,repo_type="dataset",revision=SHA)
    people=sorted({f.split("/")[1] for f in files if f.startswith("data/") and f.endswith("/QA_all/QA.json")})
    for person in people:
        qs=load(person,"QA_all/QA.json")
        rows.append({"dataset":"LifeBench","history":person,"questions":sum(bool(q.get("question")) for q in qs),"revision":SHA,"oracle_adapter":"not yet validated"})
    candidates={}
    for repo in ("stellalisy/HorizonBench","bowen-upenn/PersonaMem-v1","xiaowu0162/longmemeval-cleaned"):
        try:
            info=api.dataset_info(repo)
            candidates[repo]={"revision":info.sha,"files":[f.rfilename for f in info.siblings],"status":"schema and history independence unverified"}
        except Exception as exc:
            candidates[repo]={"status":"unavailable","error":str(exc)[:300]}
    counts={}
    for r in rows:
        c=counts.setdefault(r["dataset"],{"histories":0,"questions":0})
        c["histories"]+=1
        c["questions"]+=r["questions"]
    report={"counts":counts,"histories":rows,"candidate_datasets":candidates,"target":{"independent_histories":1000,"questions":10000},"limitations":["Inventory only. LifeBench and candidates require valid oracle annotation adapters. Multiple checkpoints are not independent histories."]}
    out=Path("results/expanded_manifest.json")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2))
    print(json.dumps(counts,indent=2))
if __name__=="__main__":main()
