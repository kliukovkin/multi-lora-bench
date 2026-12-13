import re,sys,json
sys.path.insert(0,'..');sys.path.insert(0,'.')
import numpy as np
from exp_suite import BASE_MODEL, LORA_DIR
from trace import generate_requests
import run_exp as m
out=[]
for tag,seed in [('v025_n2_s42',42),('v025_n2_s43',43),('v024_n2_s42',42)]:
    try: L=open('/workspace/b1load/cell_%s.log'%tag).read()
    except Exception as e: out.append(tag+' missing'); continue
    dirs=m.get_adapter_dirs(2,LORA_DIR['S2']); dirs=[(BASE_MODEL['S2'],dirs[i]) for i in range(2)]
    reqs=generate_requests(2,1,10,1,300,[8,512],[8,512],dirs,seed=seed)
    port={r.req_id:(0 if r.adapter_dir==dirs[0][1] else 1) for r in reqs}
    plen={r.req_id:r.prompt_len for r in reqs}
    rows=[(int(a),float(b)) for a,b in re.findall(r'req_id (\d+) prompt_len \d+ output_len \d+ request_latency ([0-9.]+) s',L)]
    for p in (0,1):
        x=[(i,l) for i,l in rows if port[i]==p]
        sent=sum(1 for i in port if port[i]==p)
        inst=[(i,l) for i,l in x if l<0.2]; real=[(i,l) for i,l in x if l>=0.2]
        out.append('%s port800%d sent %d answered %d instant %d (prompt_len min %s max %s) real %d real_p50 %.1f real_under6 %d real_prompt_max %s'%(tag,p,sent,len(x),len(inst),min([plen[i] for i,_ in inst],default='-'),max([plen[i] for i,_ in inst],default='-'),len(real),float(np.median([l for _,l in real])) if real else -1,sum(1 for _,l in real if l<6),max([plen[i] for i,_ in real],default='-')))
open('/workspace/b1load/perport.txt','w').write('\n'.join(out)+'\n')
