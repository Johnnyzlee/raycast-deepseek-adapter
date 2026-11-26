"""Paid manual checks: public/synthetic inputs, isolated state, own uploads cleaned up."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import base64
import copy
import hashlib
import json
from pathlib import Path
import re
import tempfile
import threading
import time
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer
from adapter import Adapter, DeepSeek, State, Handler, ROOT, configured_key

KEY=None
ACCOUNT=None
D=ROOT/'test-fixtures'
UPLOADS=set();UPLOAD_LOCK=threading.Lock()

class RecordingAPI(DeepSeek):
    def upload(self,data,filename,purpose,ocr=False):
        result=super().upload(data,filename,purpose,ocr)
        if not ocr and result.get('id'):
            with UPLOAD_LOCK:UPLOADS.add(result['id'])
        return result


def chat(messages,tools=None):
    body={'model':'deepseek-flash','messages':messages,'reasoning_effort':'low','max_tokens':4096,'stream':True}
    if tools:body['tools']=tools
    req=Request(BASE+'/chat/completions',data=json.dumps(body).encode(),headers={'Authorization':'Bearer '+KEY,'Content-Type':'application/json'})
    msg={'role':'assistant','content':''};calls={};finish=None;done=False;frames=0
    with urlopen(req,timeout=300) as r:
        for line in r:
            if not line.startswith(b'data:'):continue
            data=line[5:].strip()
            if data==b'[DONE]':done=True;break
            chunk=json.loads(data);frames+=1
            assert all(f in chunk for f in ('id','object','created','model','choices')),'SSE envelope missing'
            if chunk.get('error'):raise AssertionError(chunk['error']['message'])
            for c in chunk['choices']:
                delta=c.get('delta') or {};msg['content']+=delta.get('content','') or ''
                for tc in delta.get('tool_calls',[]):
                    i=tc.get('index',0);dst=calls.setdefault(i,{'id':'','type':'function','function':{'name':'','arguments':''}})
                    if tc.get('id'):dst['id']=tc['id']
                    for k in ('name','arguments'):dst['function'][k]+=tc.get('function',{}).get(k,'') or ''
                finish=c.get('finish_reason') or finish
    assert done and frames and finish in ('stop','tool_calls'),'SSE incomplete'
    if calls:msg['tool_calls']=[calls[i] for i in sorted(calls)]
    return msg


def serialize(msg):
    msg=copy.deepcopy(msg)
    msg['content']=re.sub(r'\]\(<(https?://[^>]+)>\)',r'](\1)',msg['content'])
    msg.setdefault('tool_calls',[])
    return msg


def context(messages):
    history,pending,found=STATE.restore(messages,ACCOUNT)
    assert found,'native history lost'
    return history


def evidence(history):
    native=[];local=[];file_ids=[]
    for m in history:
        for group in m.get('server_tool_calls',[]) or []:
            for c in group.get('calls',[]) or []:
                if c.get('status')=='completed':native.append({'type':c.get('type'),'action':c.get('action',{}).get('type')})
        local += [c['function']['name'] for c in m.get('tool_calls',[]) or []]
        if isinstance(m.get('content'),list):file_ids += [b['file_id'] for b in m['content'] if b.get('type')=='file' and b.get('file_id')]
    return {'native':native,'local':local,'file_count':len(set(file_ids))}


def dialogue(prompt,checks,followup,follow_checks,kind=None,extra=None):
    h=[{'role':'user','content':prompt if extra is None else [{'type':'text','text':prompt},extra]}]
    first=chat(h);assert all(c in first['content'] for c in checks),first['content'][:1800]
    h.append(serialize(first));first_context=context(h);proof=evidence(first_context)
    if kind=='search':assert any(c['type']=='deepseek_web_search' for c in proof['native']),proof
    elif kind=='url':assert any(c['type']=='deepseek_read_url' or c['action']=='open_page' for c in proof['native']),proof
    elif kind:assert kind in proof['local'],proof
    h.append({'role':'user','content':followup});second=chat(h)
    assert all(c in second['content'] for c in follow_checks),second['content'][:1800]
    h.append(serialize(second));after=evidence(context(h))
    assert after['file_count']>=proof['file_count'],'file context dropped'
    if proof['native']:assert all(c in after['native'] for c in proof['native']),'web history dropped'
    return {'first':first['content'],'followup':second['content'],'evidence':proof,'followup_evidence':after}

TOOLS=[{'type':'function','function':{'name':'compat_lookup','description':'Read-only synthetic lookup; query alpha or beta.','parameters':{'type':'object','properties':{'query':{'type':'string'}},'required':['query']}}}]

def external(kind):
    prompts={
        'chain':'Call compat_lookup query alpha and report the returned code and value. Use no other tools.',
        'parallel':'In the SAME response call compat_lookup twice, queries alpha and beta, then report their sum. Use no other tools.',
        'mixed':'In the SAME response call BOTH deepseek_open_document for '+str(D/'verification.pdf')+' AND compat_lookup query alpha. Report the document verification code and sum of document Alpha plus lookup value. Do not search.',
        'retry':'Call compat_lookup query alpha. If it gives a temporary error retry once. Report the code and value. Use no other tools.',
        'noargs':'Call compat_ping with no arguments, then report the returned code. Use no other tools.'}
    tools=TOOLS if kind!='noargs' else [{'type':'function','function':{'name':'compat_ping','description':'Read-only synthetic ping.','parameters':{'type':'object','properties':{}}}}]
    h=[{'role':'user','content':prompts[kind]}];count=0;max_parallel=0;native_mixed=False
    for _ in range(6):
        msg=chat(h,tools);calls=msg.get('tool_calls',[]);max_parallel=max(max_parallel,len(calls))
        if calls:
            native=context(h+[msg])
            native_mixed |= any({'deepseek_open_document','compat_lookup'}<={c['function']['name'] for c in m.get('tool_calls',[])} for m in native)
            msg['content']='' if not msg['content'] else '**'+msg['content']+'**'
        h.append(msg)
        if not calls:break
        for c in reversed(calls):
            count+=1;args=json.loads(c['function']['arguments'] or '{}')
            if kind=='noargs':c['function']['arguments']=None;msg['content']=None
            result={'error':'temporary unavailable; retry once'} if kind=='retry' and count==1 else {'code':'LARCH-9137','value':5 if args.get('query')=='beta' else 37}
            h.append({'role':'tool','tool_call_id':c['id'],'content':json.dumps([result] if args.get('query')=='beta' else result)})
    else:raise AssertionError('tool loop did not terminate')
    checks={'chain':['37','LARCH-9137'],'parallel':['42'],'mixed':['ORBIT-7391','54'],'retry':['37','LARCH-9137'],'noargs':['LARCH-9137']}[kind]
    assert all(c in msg['content'] for c in checks),msg['content'][:1800]
    assert count>=1,'tool not invoked'
    if kind=='parallel':assert max_parallel==2,'model did not invoke in parallel'
    if kind=='mixed':assert native_mixed,'model did not make mixed calls'
    if kind=='retry':assert count==2,'retry count '+str(count)
    if kind=='chain':
        h.append({'role':'user','content':'Now call compat_lookup query beta. Then give the alpha code and alpha+beta total. Use no other tools.'})
        nxt=chat(h,tools);assert nxt.get('tool_calls'),nxt
        h.append(nxt)
        for c in nxt['tool_calls']:h.append({'role':'tool','tool_call_id':c['id'],'content':'[{"value":5}]'})
        last=chat(h,tools);assert 'LARCH-9137' in last['content'] and '42' in last['content'],last
    else:
        h.append({'role':'user','content':'Repeat the previous final result, without calling tools.'});last=chat(h,tools)
        assert all(c in last['content'] for c in checks),last
    return {'external_calls':count,'max_parallel':max_parallel,'mixed':native_mixed,'first':msg['content'],'followup':last['content']}


def run(name,fn):
    start=time.monotonic()
    try:r={'test':name,'passed':True,'result':fn()}
    except Exception as exc:r={'test':name,'passed':False,'error':str(exc).replace(KEY,'[REDACTED]')[:2000]}
    r['seconds']=round(time.monotonic()-start,1)
    print(json.dumps({k:v for k,v in r.items() if k!='result'},ensure_ascii=False),flush=True)
    return r


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--only', nargs='*')
    parser.add_argument('--output', default='followup-live-results.json')
    args=parser.parse_args()
    KEY=configured_key()
    ACCOUNT=hashlib.sha256(KEY.encode()).hexdigest()[:24]
    settings_path=ROOT/'settings.json'
    settings=json.loads((settings_path if settings_path.exists() else ROOT/'settings.example.json').read_text())
    settings['allowed_roots']=[str(D)]
    img={'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode((D/'shapes.png').read_bytes()).decode()}}
    pdf={'type':'file','file':{'filename':'verification.pdf','file_data':base64.b64encode((D/'verification.pdf').read_bytes()).decode()}}
    jobs=[
      ('search-followup',lambda:dialogue('实际联网搜索 Python 官方下载网站，给出官网链接，简短回答。',['python.org'],'根据刚才查到的结果，再给出官方主域名，不必再查。',['python.org'],'search')),
      ('url-followup',lambda:dialogue('实际读取 https://www.iana.org/help/example-domains 并概括，不要只凭记忆。',['example'],'按刚才读取的页面，列出两个示例域名，不必再查。',['example.com','example.org'],'url')),
      ('image-local-followup',lambda:dialogue('用 deepseek_view_image 读 '+str(D/'shapes.png')+'，描述左右形状颜色。用中文，不联网。',['红','蓝'],'不用再读取，右侧是什么颜色和形状？中文回答。',['蓝','圆'],'deepseek_view_image')),
      ('image-attachment-followup',lambda:dialogue('描述所附图片左右形状颜色。中文回答，不联网。',['红','蓝'],'不用再读取，左边是什么颜色？中文回答。',['红'],extra=img)),
      ('pdf-followup',lambda:dialogue('用 deepseek_open_document 读 '+str(D/'verification.pdf')+'，返回校验码和 Alpha/Beta 值。',['ORBIT-7391','17','25'],'不用再读文档，Alpha+Beta 是多少？',['42'],'deepseek_open_document')),
      ('pdf-attachment-followup',lambda:dialogue('读取附件返回校验码和两个数值。',['ORBIT-7391','17','25'],'不用再读取，两个数相加是多少？',['42'],extra=pdf)),
      ('docx-followup',lambda:dialogue('用 deepseek_open_document 读 '+str(D/'verification.docx')+'，返回校验码和任务数。',['CEDAR-4826','37'],'不用再读，任务数量加5是多少？',['42'],'deepseek_open_document')),
      ('pptx-followup',lambda:dialogue('用 deepseek_open_document 读 '+str(D/'verification.pptx')+'，返回校验码和图中左右形状颜色。中文回答。',['RIVER-8612','红','蓝'],'不用再读取，右侧是什么颜色？中文回答。',['蓝'],'deepseek_open_document')),
      ('xlsx-followup',lambda:dialogue('用 deepseek_open_document 读 '+str(D/'verification.xlsx')+'，返回校验码和 Alpha/Beta 值。',['MEADOW-2573','17','25'],'不用再读取，Alpha+Beta 是多少？',['42'],'deepseek_open_document')),
      ('ocr-followup',lambda:dialogue('必须用 deepseek_ocr 对 '+str(D/'verification.pdf')+' 做文字识别，返回识别到的校验码和两个数值。不要使用其他工具。',['ORBIT-7391','17','25'],'不用再次识别，刚才的校验码数字部分是什么？',['7391'],'deepseek_ocr')),
      ('file-error-recovery',lambda:dialogue('用 deepseek_open_document 读 '+str(D/'missing.pdf')+'，如果文件不存在，简短说明失败，不要编造内容。',[],'现在用 deepseek_open_document 读 '+str(D/'verification.docx')+' 并给出校验码。',['CEDAR-4826'],'deepseek_open_document')),
    ]
    for kind in ('chain','parallel','mixed','retry','noargs'):jobs.append(('external-'+kind,lambda kind=kind:external(kind)))
    jobs += [
      ('ocr-image-followup',lambda:dialogue('必须用 deepseek_ocr 识别 '+str(D/'ocr-page.png')+'，返回校验码和 Alpha/Beta 值。不要用其他工具。',['ORBIT-7391','17','25'],'根据刚才 OCR 结果，Alpha+Beta 是多少？不用再次识别。',['42'],'deepseek_ocr')),
      ('ocr-document-recovery',lambda:dialogue('用 deepseek_ocr 识别 '+str(D/'verification.pdf')+'，给出识别到的内容。如果缺少内容，请说明未识别到，不要猜测。',[],'现在用 deepseek_open_document 读取同一个文件核对原文，并返回 verification code。',['ORBIT-7391'],'deepseek_ocr')),
    ]
    if args.only:jobs=[(n,f) for n,f in jobs if n in args.only]
    assert jobs,'No matching tests'
    results=[]
    with tempfile.TemporaryDirectory(prefix='deepseek-compat-') as tmp:
        STATE=State(tmp)
        class TestHandler(Handler):adapter=Adapter(settings,STATE,RecordingAPI)
        server=ThreadingHTTPServer(('127.0.0.1',0),TestHandler);BASE=f'http://127.0.0.1:{server.server_port}'
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            with ThreadPoolExecutor(max_workers=3) as pool:
                for f in as_completed([pool.submit(run,n,fn) for n,fn in jobs]):
                    results.append(f.result())
                    (ROOT/args.output).write_text(json.dumps(results,ensure_ascii=False,indent=2))
        finally:
            server.shutdown();server.server_close();thread.join();STATE.db.close()
            deleted=0;failures=0
            for fid in UPLOADS:
                try:
                    with DeepSeek(KEY).open('/files/'+fid,method='DELETE') as r:
                        deleted+=bool(json.load(r).get('deleted'))
                except Exception:failures+=1
            print(json.dumps({'test_uploads_deleted':deleted,'cleanup_errors':failures}),flush=True)
    print('Passed:',sum(r['passed'] for r in results),'/',len(results),flush=True)
    raise SystemExit(0 if all(r['passed'] for r in results) else 1)
