import json,time,urllib.request
out=[]
for port in (8000,8001):
    for plen,mx in ((20,16),(60,16),(300,64)):
        d=json.dumps({'prompt':'Hello '*plen,'max_tokens':mx,'ignore_eos':True}).encode()
        t=time.time()
        try:
            r=urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:%d/generate'%port,data=d,headers={'Content-Type':'application/json'}),timeout=120)
            b=r.read().decode(); 
            try: txt=json.loads(b)['text'][0]; extra=len(txt)-len('Hello '*plen)
            except Exception as e: extra='parse:'+b[:80]
            out.append('port %d prompt_words %d max_tokens %d status %d secs %.2f body_len %d generated_chars %s'%(port,plen,mx,r.status,time.time()-t,len(b),extra))
        except Exception as e:
            out.append('port %d prompt_words %d ERR %r secs %.1f'%(port,plen,e,time.time()-t))
open('/workspace/b1load/probe.txt','w').write('\n'.join(out)+'\n')
