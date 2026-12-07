"""Synthetic stress suite, reported separately from external benchmarks.
Oracle annotations come from observed updates, never question answers.
"""
import argparse
import json
import random
from pathlib import Path
from progression_memory.benchmarks.meme_oracle_three_arm import evaluate
from progression_memory.benchmarks.meme_oracle_maintenance import measure

ARMS=("raw_dense","wiki_adaptive","v2_compact_adaptive")
TOPICS={
    "career goal": ("backend engineer","data scientist","product engineer","research engineer","security engineer","ML engineer"),
    "home city": ("Toronto","Montreal","Vancouver","Calgary","Ottawa","Halifax"),
    "preferred exercise": ("cycling","running","swimming","rowing","walking","climbing"),
    "study subject": ("statistics","economics","biology","history","physics","design"),
    "preferred cuisine": ("Thai","Italian","Korean","Greek","Mexican","Indian"),
    "travel budget": ("500 dollars","800 dollars","1200 dollars","1500 dollars","2000 dollars","2500 dollars"),
    "work schedule": ("Monday","Tuesday","Wednesday","Thursday","Friday","Saturday"),
    "preferred transport": ("train","bus","bicycle","car","subway","walking"),
}
DISTRACTORS=("I read an article this morning.","The weather has been variable lately.","I finished some errands yesterday.","I had a conversation with a colleague.","I spent some time organizing my notes.")
CURRENT=("What is my current {topic}?","Which {topic} do I have now?","Tell me my latest {topic}.")
HISTORY=("What has my {topic} been over time? Give all values in chronological order.","List my previous and current {topic} in order.")
def generate(count=1000,seed=20261207):
    for i in range(count):
        rng=random.Random(seed+i)
        topics=rng.sample(list(TOPICS),6)
        state={t:[] for t in topics}
        sessions=[]
        blocks=[]
        for step in range(12):
            turns=[]; facts=[]
            selected=topics if step==0 else rng.sample(topics,rng.randint(1,3))
            for t in selected:
                choices=[v for v in TOPICS[t] if v not in state[t]]
                if not choices:continue
                value=rng.choice(choices)
                state[t].append(value)
                turns.append({"role":"user","content":rng.choice(DISTRACTORS)})
                facts.append({"entity":t,"value":value,"conveyed":True,"conveyed_in_turn":len(turns)})
                turns.append({"role":"user","content":f"My {t} is now {value}."})
                turns.append({"role":"assistant","content":"Noted."})
            sessions.append({"conversation":turns,"gold_facts":facts})
            if step in (5,11):
                qs=[]
                for t in rng.sample(topics,3):
                    value=state[t][-1]
                    qs.append({"question":rng.choice(CURRENT).format(topic=t),"task_type":"Cas","entity":[t],"entity_values":{t:value},"answer":value})
                for t in rng.sample(topics,2):
                    values=list(state[t])
                    qs.append({"question":rng.choice(HISTORY).format(topic=t),"task_type":"Tr","entity":[t],"entity_values":{t:values},"answer":"; ".join(values)})
                blocks.append({"position_after_session":step+1,"questions":qs})
        yield {"episode_id":f"synthetic-{i:05d}","domain":"synthetic_personal","sessions":sessions,"before_questions":blocks[:1],"after_questions":blocks[1:],"dependency_edges_used":[]}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",required=True)
    p.add_argument("--episodes",type=int,default=1000)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--shard",type=int,default=0)
    a=p.parse_args()
    assert a.episodes>0 and 0<=a.shard<a.shards
    episodes=[e for i,e in enumerate(generate(a.episodes)) if i%a.shards==a.shard]
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    result=evaluate(episodes,out,0,arms=ARMS)
    assert result["qa_contexts"]==len(episodes)*10*15
    result["dataset"]="synthetic-longitudinal-v1"
    result["dataset_revision"]="seed-20261207"
    result["limitations"]=["Generated template histories; not independent real users or external generalization evidence.","Only current-state and temporal-transition QA; no absence, deletion or dependency claims."]
    (out/"factorial.json").write_text(json.dumps(result))
    (out/"maintenance.json").write_text(json.dumps(measure(episodes)))
    (out/"dataset.json").write_text(json.dumps(episodes))
if __name__=="__main__":main()
