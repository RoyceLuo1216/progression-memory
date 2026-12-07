import argparse
import json
from collections import defaultdict
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",required=True)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    rows={}
    for path in Path(a.input).rglob("scores.jsonl"):
        for line in path.read_text().splitlines():
            r=json.loads(line)
            if r["key"] in rows:raise ValueError("duplicate key")
            rows[r["key"]]=r
    groups=defaultdict(list)
    for r in rows.values():
        groups[(r["episode"],r["qid"])].append(r)
    arms={"raw_dense","wiki_adaptive","v2_compact_adaptive"}
    budgets={400,800,1600,3200,6400}
    expected={(a,b) for a in arms for b in budgets}
    matched=[r for g in groups.values() if len(g)==15 and {(r["arm"],r["budget"]) for r in g}==expected for r in g]
    scored=[r for g in groups.values() if len(g)==15 and {(r["arm"],r["budget"]) for r in g}==expected and all(r["semantic_correct"] is not None for r in g) for r in g]
    summary=[]
    for arm in sorted(arms):
        for b in sorted(budgets):
            for task in ["ALL",*sorted({r["task"] for r in matched})]:
                sel=[r for r in scored if r["arm"]==arm and r["budget"]==b and (task=="ALL" or r["task"]==task)]
                out={"arm":arm,"budget":b,"task":task,"n":len(sel)}
                for m in ("semantic_correct","similarity","exact_match"):
                    v=[r[m] for r in sel if r[m] is not None]
                    out[m]=sum(v)/len(v) if v else None
                    out[m+"_n"]=len(v)
                summary.append(out)
    report={"rows":len(rows),"questions":len(groups),"matched_questions":len(matched)//15,"fully_judged_questions":len(scored)//15,"missing_judgments":sum(r["semantic_correct"] is None for r in rows.values()),"summary":summary}
    Path(a.output).write_text(json.dumps(report,indent=2))
    if len(rows)!=17820 or len(matched)!=17820:raise RuntimeError("incomplete experiment")
if __name__=="__main__":main()
