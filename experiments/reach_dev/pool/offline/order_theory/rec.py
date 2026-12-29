import json
p='/Users/kieugiangbien/.claude/projects/-Users-kieugiangbien-Downloads-Project-Diffusion-collapse/bebaf540-a1df-45da-ba33-5d572a067eb4/subagents/agent-a764964d0a94daa7b.jsonl'
F=[]
def walk(o):
    if isinstance(o,dict):
        c=o.get('command')
        if isinstance(c,str) and '01_dllm_diversity_new.md' in c and "cat >" in c: F.append(c)
        for v in o.values(): walk(v)
    elif isinstance(o,list):
        for v in o: walk(v)
for l in open(p):
    if '01_dllm_diversity_new' in l: walk(json.loads(l))
b=max(F,key=len); t=b.split("<<'EOF'\n",1)[1].split("\nEOF",1)[0]; open('draft.md','w').write(t); print(len(F),len(t))
