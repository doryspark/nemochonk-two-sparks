"""Local HTTP contract check with a simulated engine. No tokenizer, SSH or GPU."""
import io
import json
from pathlib import Path
import sys
import threading
import urllib.error
import urllib.request
from unittest.mock import patch, Mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'api'))
import server_v5 as api


def rpc(request, **kwargs):
    assert request['op']=='generate'
    assert request['tokens']==[11,12]
    assert request['prefix_cache'] is False
    events=[dict(event='prefill_done',ttft_ms=20,prefix_reused=0),
            dict(event='token',id=1456),
            dict(event='done',generated=1,finish_reason='stop',mtp=False,
                 paired_2way_steps=1,solo_steps=0,max_batch_seen=2,
                 mtp_depth=0,kv_mode='replicated',decode_tok_s=5)]
    return Mock(stdout=io.BytesIO(b''.join(json.dumps(e).encode()+b'\n' for e in events)))


def main():
    assert api.HOST=='127.0.0.1'
    tok=Mock()
    tok.encode_chat_openai.return_value=([11,12],[], 'low',None,None)
    tok.decode.return_value='OK'
    status={'ready':True,'engine':'r05-v5.4-fixture'}
    with patch.object(api,'open_spark_rpc',rpc), patch.object(api,'TOK',tok), \
         patch.object(api,'query_engine_status_fast',return_value=(status,None)), \
         api.ThreadingHTTPServer((api.HOST,0),api.Handler) as srv:
        url=f'http://127.0.0.1:{srv.server_port}/v1/chat/completions'
        thread=threading.Thread(target=srv.serve_forever,daemon=True)
        thread.start()
        try:
            for stream in (False,True):
                body=dict(stream=stream,mtp=False,messages=[dict(role='user',content='Reply OK')])
                req=urllib.request.Request(url,json.dumps(body).encode(),headers={'Content-Type':'application/json'})
                with urllib.request.urlopen(req,timeout=6) as response:
                    raw=response.read().decode()
                if stream:
                    chunks=[json.loads(l[6:]) for l in raw.splitlines() if l.startswith('data: {')]
                    final=chunks[-1]
                    assert any(c['choices'][0]['delta'].get('content')=='OK' for c in chunks)
                else:
                    final=json.loads(raw)
                    assert final['choices'][0]['message']['content']=='OK'
                m=final['r05_metrics']
                assert (m['max_batch_seen'],m['paired_2way_steps'],m['mtp_depth'],m['kv_mode'])==(2,1,0,'replicated')
            req.add_header('Origin','https://example.invalid')
            try:
                urllib.request.urlopen(req,timeout=6)
            except urllib.error.HTTPError as e:
                assert e.code==403
            else:
                raise AssertionError('Unexpected browser access')
        finally:
            srv.shutdown()
            thread.join()
    print('Local adapter fixtures passed')


if __name__=='__main__':
    main()
