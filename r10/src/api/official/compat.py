"""Old habits of our API (before R10), one by one, on top of the official front end. NC422_OLD is a list of names with commas; empty (default): exactly the official behaviour.
  max_tokens        no limit given -> 1,024 (official: as much as fits)          temperature   not given -> 0 (official: 1.0)
  drop_thinking     thinking of earlier turns is not shown to the model again (official: it is)
  usage             streams end with the token counts without being asked        reasoning_content   the thinking is also given under its old name
  health            GET /health answers with the state of the engine as JSON (official: empty)
  medium            reasoning_effort medium means high (official: only low, high and max exist)"""
import json, os

NAMES = ('max_tokens', 'temperature', 'drop_thinking', 'usage', 'reasoning_content', 'health', 'medium')


def names():
    on = {x.strip() for x in os.environ.get('NC422_OLD', '').split(',') if x.strip()}
    if on - set(NAMES):
        raise SystemExit(f'NC422_OLD: unknown {sorted(on - set(NAMES))}; possible are {", ".join(NAMES)}')
    return on


def no_thinking(messages):
    """The history without thinking: fields and parts of the content"""
    out = []
    for m in messages:
        if isinstance(m, dict) and m.get('role') == 'assistant':
            m = {k: v for k, v in m.items() if k not in ('reasoning', 'reasoning_content')}
            if isinstance(m.get('content'), list):
                m['content'] = [p for p in m['content'] if not (isinstance(p, dict) and p.get('type') == 'thinking')] or None
        out.append(m)
    return out


def both(o):
    """reasoning -> also reasoning_content, in a whole answer or a piece of a stream"""
    for c in o.get('choices') or []:
        for k in ('message', 'delta'):
            if isinstance(c.get(k), dict) and c[k].get('reasoning') is not None:
                c[k]['reasoning_content'] = c[k]['reasoning']
    return o


class Compat:
    """ASGI middleware"""
    def __init__(self, app):
        self.app, self.on = app, names()

    async def __call__(self, scope, receive, send):
        path = scope.get('path', '')
        if scope['type'] != 'http' or not self.on or path not in ('/v1/chat/completions', '/v1/completions', '/health'):
            return await self.app(scope, receive, send)
        if path == '/health':
            return await (self.health(send) if 'health' in self.on else self.app(scope, receive, send))
        raw = b''
        while True:
            m = await receive()
            if m['type'] != 'http.request':
                return
            raw += m.get('body', b'')
            if not m.get('more_body'):
                break
        try:
            q = json.loads(raw)
        except ValueError:
            q = None
        if isinstance(q, dict):
            if 'max_tokens' in self.on and q.get('max_tokens') is None and q.get('max_completion_tokens') is None:
                q['max_tokens'] = 1024
            if 'temperature' in self.on and q.get('temperature') is None:
                q['temperature'] = 0
            if 'medium' in self.on and q.get('reasoning_effort') == 'medium':
                q['reasoning_effort'] = 'high'
            if 'drop_thinking' in self.on and isinstance(q.get('messages'), list):
                q['messages'] = no_thinking(q['messages'])
            if 'usage' in self.on and q.get('stream') is True and not q.get('stream_options'):
                q['stream_options'] = {'include_usage': True}
            raw = json.dumps(q).encode()
        scope = dict(scope, headers=[(k, v) for k, v in scope['headers'] if k.lower() != b'content-length'] + [(b'content-length', str(len(raw)).encode())])
        sent = False

        async def get():
            nonlocal sent
            if sent:
                return await receive()                              # tells when the client hangs up
            sent = True
            return {'type': 'http.request', 'body': raw, 'more_body': False}
        if 'reasoning_content' not in self.on:
            return await self.app(scope, get, send)
        head, body = None, b''

        async def put(m):
            nonlocal head, body
            if m['type'] == 'http.response.start':
                head = m
                kind = dict(m['headers']).get(b'content-type', b'')
                head['nc'] = 'stream' if kind.startswith(b'text/event-stream') else 'json' if kind.startswith(b'application/json') and m['status'] == 200 else ''
                if head['nc'] != 'json':
                    await send({k: v for k, v in m.items() if k != 'nc'})
            elif m['type'] != 'http.response.body' or not head or not head['nc']:
                await send(m)
            elif head['nc'] == 'json':
                body += m.get('body', b'')
                if not m.get('more_body'):
                    b = json.dumps(both(json.loads(body)), ensure_ascii=False, separators=(',', ':')).encode()
                    await send({'type': 'http.response.start', 'status': 200, 'headers': [(k, v) for k, v in head['headers'] if k != b'content-length'] + [(b'content-length', str(len(b)).encode())]})
                    await send({'type': 'http.response.body', 'body': b})
            else:
                body += m.get('body', b'')
                cut = body.rfind(b'\n\n') + 2 if b'\n\n' in body else 0
                now, body = (body[:cut], body[cut:]) if m.get('more_body') else (body, b'')
                out = [b'data: ' + json.dumps(both(json.loads(x[6:])), ensure_ascii=False, separators=(',', ':')).encode() if x.startswith(b'data: {') and b'"reasoning"' in x else x for x in now.split(b'\n\n')]
                await send(dict(m, body=b'\n\n'.join(out)))
        await self.app(scope, get, put)

    async def health(self, send):
        from spark_core import Status
        s = dict(Status.core.state if Status.core else {}, front_end='vllm-16916ca8')
        b = json.dumps(s).encode()
        await send({'type': 'http.response.start', 'status': 200 if s.get('ready') else 503, 'headers': [(b'content-type', b'application/json'), (b'content-length', str(len(b)).encode())]})
        await send({'type': 'http.response.body', 'body': b})
