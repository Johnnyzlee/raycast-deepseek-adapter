"""Client-format and multi-tool regression checks; no live API calls."""
import copy
import json
from pathlib import Path
import threading
import unittest
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer
import test_adapter as baseline
from test_adapter import FakeAPI, response, call, collect
from adapter import Adapter, AdapterError, FileTools, State, Handler, signature


class FollowupTests(unittest.TestCase):
    setUp = baseline.AdapterTests.setUp
    tearDown = baseline.AdapterTests.tearDown
    body = baseline.AdapterTests.body

    def test_empty_assistant_variants_and_argument_forms(self):
        for content in ('', None, [], 'omitted'):
            for arguments in ('{}', {}, None, 'omitted', ''):
                with self.subTest(content=content, arguments=arguments):
                    api=FakeAPI([response(calls=[call('finder-read',{},'lookup')]),response('done')])
                    a=Adapter(self.settings,self.state,lambda _:api);b=self.body(str((content,arguments)))
                    answer=collect(a.run(b,'key'))
                    if content=='omitted':answer.pop('content')
                    else:answer['content']=content
                    if arguments=='omitted':answer['tool_calls'][0]['function'].pop('arguments')
                    else:answer['tool_calls'][0]['function']['arguments']=arguments
                    b['messages'] += [answer,{'role':'tool','tool_call_id':'lookup','content':'{"value":37}'}]
                    collect(a.run(b,'key'))
                    prior=next(m for m in api.requests[-1]['messages'] if m.get('tool_calls'))
                    self.assertEqual(prior['reasoning_content'],'test reasoning')
                    self.assertEqual(prior['tool_calls'][0]['function']['arguments'],'{}')

    def test_link_reserialization_keeps_file_and_native_web(self):
        native=[{'index':0,'calls':[{'type':'deepseek_web_search','status':'completed'}]}]
        api=FakeAPI([response(calls=[call('deepseek_open_document',{'path':str(self.path)})]),response('[A](<https://example.com>)',native=native),response('follow')])
        a=Adapter(self.settings,self.state,lambda _:api);b=self.body();answer=collect(a.run(b,'key'))
        answer['content']=answer['content'].replace('<','').replace('>','');answer['tool_calls']=[]
        b['messages'] += [answer,{'role':'user','content':'continue'}];collect(a.run(b,'key'))
        ms=api.requests[-1]['messages']
        self.assertTrue(any(m.get('server_tool_calls')==native for m in ms))
        self.assertIn('file-api-test123',json.dumps(ms))
        self.assertEqual(len(api.uploads),1)

    def test_pending_intro_edit_keeps_mixed_files(self):
        api=FakeAPI([response('Checking source',calls=[call('deepseek_open_document',{'path':str(self.path)}),call('finder-read',{},'ext')]),response('done')])
        a=Adapter(self.settings,self.state,lambda _:api);b=self.body();answer=collect(a.run(b,'key'))
        answer['content']='Checking **source**'
        b['messages'] += [answer,{'role':'tool','tool_call_id':'ext','content':'37'}]
        collect(a.run(b,'key'));ms=api.requests[-1]['messages']
        self.assertIn('file-api-test123',json.dumps(ms))
        self.assertEqual({m['tool_call_id'] for m in ms if m['role']=='tool'},{'call-doc','ext'})
        last_result=max(i for i,m in enumerate(ms) if m['role']=='tool')
        attachment=next(i for i,m in enumerate(ms) if isinstance(m.get('content'),list))
        self.assertGreater(attachment,last_result)

    def test_parallel_failure_then_retry_keeps_reasoning(self):
        api=FakeAPI([response(calls=[call('finder-read',{'q':'a'},'a'),call('finder-read',{'q':'b'},'b')]),response(calls=[call('finder-read',{'q':'b'},'retry')]),response('42'),response('43')])
        a=Adapter(self.settings,self.state,lambda _:api);b=self.body()
        first=collect(a.run(b,'key'));b['messages'] += [first,{'role':'tool','tool_call_id':'b','content':'{"error":"temporary"}'},{'role':'tool','tool_call_id':'a','content':'[{"value":37}]'}]
        second=collect(a.run(b,'key'));b['messages'] += [second,{'role':'tool','tool_call_id':'retry','content':'{"value":5}'}]
        answer=collect(a.run(b,'key'));b['messages'] += [answer,{'role':'user','content':'plus one'}]
        self.assertEqual(collect(a.run(b,'key'))['content'],'43')
        ms=api.requests[-1]['messages']
        self.assertEqual(sum(bool(m.get('tool_calls')) for m in ms),2)
        self.assertTrue(all(m.get('reasoning_content') for m in ms if m.get('tool_calls')))

    def test_pending_alias_is_scoped_persistent_and_exact(self):
        visible=[{'role':'user','content':'q'},{'role':'assistant','content':'Checking','tool_calls':[call('lookup',{'q':'a'},'id1')]}]
        native=[{'role':'assistant','content':'private','reasoning_content':'native'}]
        self.state.remember(visible,native,[],'account')
        reopened=State(self.state.path.parent)
        try:
            replay=copy.deepcopy(visible);replay[-1]['content']='Checking **now**'
            self.assertTrue(reopened.restore(replay,'account')[2])
            self.assertFalse(reopened.restore(replay,'other')[2])
            for change in ('id','args','prefix'):
                altered=copy.deepcopy(replay)
                if change=='id':altered[-1]['tool_calls'][0]['id']='id2'
                elif change=='args':altered[-1]['tool_calls'][0]['function']['arguments']='{"q":"b"}'
                else:altered[0]['content']='different'
                self.assertFalse(reopened.restore(altered,'account')[2])
        finally:reopened.db.close()

    def test_code_link_formatting_is_not_normalized(self):
        self.assertNotEqual(signature([{'role':'assistant','content':'`[A](<https://example.com>)`'}]),signature([{'role':'assistant','content':'`[A](https://example.com)`'}]))

    def test_legacy_checkpoint_survives_upgrade(self):
        visible=[{'role':'user','content':'q'},{'role':'assistant','content':'[A](<https://example.com>)'}]
        native=[{'role':'assistant','content':'native','reasoning_content':'keep'}]
        self.state.put('conversations','account:'+signature(visible,True),{'messages':native,'pending_files':[]})
        self.assertEqual(self.state.restore(visible,'account')[0],native)

    def test_ocr_stop_is_not_claimed_as_verified_recognition(self):
        class EmptyOCR(FakeAPI):
            def upload(self,*args,**kwargs):
                return {'page_count':1,'pages':[{'index':0,'text':'','finish_reason':'stop'}]}
        result,_=FileTools(self.settings,self.state,EmptyOCR([]),'account').execute('deepseek_ocr',{'path':str(self.path)})
        self.assertFalse(result['incomplete'])  # No transport truncation.
        self.assertFalse(result['recognition_verified'])
        self.assertIn('不保证识别无遗漏',result['notice'])

    def test_error_http_sse_envelope_and_next_request(self):
        api=FakeAPI([response('OK')]);a=Adapter(self.settings,self.state,lambda _:api)
        class TestHandler(Handler):
            adapter=a
            key_getter=staticmethod(lambda:'test-key')
        server=ThreadingHTTPServer(('127.0.0.1',0),TestHandler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            for model,expect_error in (('invalid',True),('deepseek-flash',False)):
                body={'model':model,'messages':[{'role':'user','content':'q'}],'stream':True}
                req=Request(f'http://127.0.0.1:{server.server_port}/chat/completions',data=json.dumps(body).encode(),headers={'Authorization':'Bearer test-key','Content-Type':'application/json'})
                with urlopen(req,timeout=10) as r:lines=r.read().decode().splitlines()
                self.assertIn('data: [DONE]',lines)
                frames=[json.loads(l[5:]) for l in lines if l.startswith('data:') and '[DONE]' not in l]
                self.assertTrue(all(all(k in f for k in ('id','object','created','model','choices')) for f in frames))
                self.assertEqual(any('error' in f for f in frames),expect_error)
        finally:server.shutdown();server.server_close();thread.join()


if __name__=='__main__':unittest.main()
