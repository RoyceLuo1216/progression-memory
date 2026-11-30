"""Run frozen contexts through an OpenAI-compatible local llama.cpp server."""
import argparse
import hashlib
import json
import re
import time
import urllib.request
from pathlib import Path

def key(row):
    return hashlib.sha256(json.dumps([row.get("dataset","MEME"),row["episode"],row["qid"],row["arm"],row["budget"]]).encode()).hexdigest()

def normalize(s):
    return re.sub(r"[^\w]+","",str(s).casefold())

def score(row,answer):
    ref=row["reference"]
    q=ref.get("question_annotation",{})
    gold=ref.get("answer",q.get("expected_answer",q.get("gold_answer",q.get("answer"))))
    if ref.get("correct_letter"):
        m=re.fullmatch(r"\s*([A-Z])\s*[.)]?\s*",answer.upper())
        return {"multiple_choice":int(bool(m and m[1]==str(ref["correct_letter"]).upper()))}
    out={}
    if gold is not None and isinstance(gold,(str,int,float)):
        out["exact_match"]=int(normalize(answer)==normalize(gold))
    if row.get("task")=="Tr":
        values=q.get("entity_values",{})
        atoms=[str(x) for v in values.values() for x in (v if isinstance(v,list) else [v]) if x is not None]
        pos=0
        for atom in atoms:
            idx=answer.casefold().find(atom.casefold(),pos)
            if idx<0:
                out["ordered_values"]=0
                break
            pos=idx+len(atom)
        else:
            if atoms:out["ordered_values"]=1
    return out

def generate(endpoint,row):
    assert len(row["context"])<=row["budget"]
    system="Answer the question using only the supplied memory. If evidence is missing, say unknown. For historical sequences give all values in chronological order. For multiple-choice questions return only the option letter. Answer in the question's language. Be concise."
    payload={"model":"local","messages":[{"role":"system","content":system},{"role":"user","content":"MEMORY:\n"+row["context"]+"\n\nQUESTION:\n"+row["question"]}],"temperature":0,"max_tokens":128,"chat_template_kwargs":{"enable_thinking":False}}
    req=urllib.request.Request(endpoint.rstrip("/")+"/v1/chat/completions",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
    start=time.monotonic()
    with urllib.request.urlopen(req,timeout=300) as response:
        result=json.load(response)
    return result["choices"][0]["message"].get("content") or "",result.get("usage",{}),time.monotonic()-start,result["choices"][0].get("finish_reason")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--contexts",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--endpoint",default="http://127.0.0.1:8080")
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--limit",type=int,default=0)
    a=p.parse_args()
    assert 0<=a.shard<a.shards
    dest=Path(a.output);dest.parent.mkdir(parents=True,exist_ok=True)
    done={json.loads(x)["key"] for x in dest.read_text().splitlines()} if dest.exists() else set()
    count=0
    with dest.open("a") as f:
        for line in Path(a.contexts).open():
            r=json.loads(line); k=key(r)
            # Keep all arms of a question in the same shard.
            group=int(hashlib.sha256((r["episode"]+":"+r["qid"]).encode()).hexdigest(),16)
            if group%a.shards!=a.shard or k in done:continue
            answer,usage,seconds,finish=generate(a.endpoint,r)
            result={**r,"key":k,"answer":answer,"usage":usage,"seconds":seconds,"finish_reason":finish,"scores":score(r,answer)}
            f.write(json.dumps(result,ensure_ascii=False)+"\n");f.flush()
            count+=1
            if count%20==0:print("completed",count,flush=True)
            if a.limit and count>=a.limit:break
    print("completed new",count,flush=True)

if __name__=="__main__":main()
