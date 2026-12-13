import re,sys
sys.path.insert(0,'..');sys.path.insert(0,'.')
import numpy as np
from exp_suite import BASE_MODEL, LORA_DIR
from trace import generate_requests
import run_exp as m
tag='x025_n2_s42_len'
L=open('/workspace/b1load/cell_%s.log'%tag).read()
dirs=m.get_adapter_dirs(2,LORA_DIR['S2']); dirs=[(BASE_MODEL['S2'],dirs[i]) for i in range(2)]
reqs=generate_requests(2,1,10,1,300,[8,512],[8,512],dirs,seed=42)
port={r.req_id:(0 if r.adapter_dir==dirs[0][1] else 1) for r in reqs}
rows=[(int(a),int(p),int(o),float(l),int(c)) for a,p,o,l,c in re.findall(r'req_id (\d+) prompt_len (\d+) output_len (\d+) request_latency ([0-9.]+) s, out_chars (\d+)',L)]
for pt in (0,1):
    x=[r for r in rows if port[r[0]]==pt]; sent=sum(1 for i in port if port[i]==pt)
    gen=[(c-6*p-14) for _,p,o,l,c in x]
    empty=[r for r,g in zip(x,gen) if g<=5]; full=[r for r,g in zip(x,gen) if g>=r[2]]
    part=len(x)-len(empty)-len(full)
    print('PORT 800%d sent %d answered %d not_answered %d empty_body %d (max_latency %.2f, prompt_len min %s) partial %d full %d full_latency_p50 %.1f full_under6s %d median_gen_chars_per_requested_token %.2f min_out_chars %d'%(pt,sent,len(x),sent-len(x),len(empty),max([r[3] for r in empty],default=-1),min([r[1] for r in empty],default='-'),part,len(full),float(np.median([r[3] for r in full])) if full else -1,sum(1 for r in full if r[3]<6),float(np.median([g/r[2] for r,g in zip(x,gen)])) if x else -1,min([r[4] for r in x],default=-1)))
