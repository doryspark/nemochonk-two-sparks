"""A door for requests with pictures. The official code keeps the decoded pictures of a request in memory until its answer is over (up to 716 MB per request) and this computer is small: when all together would need more
than NC422_DECODED_MB, later requests with pictures wait here, in order, until others are done. Text requests pass at once. Nothing else is changed."""
import asyncio, base64, collections, io, json, os

LIMIT = int(os.environ.get('NC422_DECODED_MB', '1200')) << 20
UNKNOWN = 48 << 20                                                  # a picture behind a link or of unknown size: a photo of 12 megapixels


def size(b64):
    from PIL import Image
    try:
        for n in (1 << 16, len(b64)):                               # the size is written at the beginning, but a JPEG may have a small copy of itself before it
            try:
                w, h = Image.open(io.BytesIO(base64.b64decode(b64[:n - n % 4]))).size
                return w * h * 4                                    # so much a pixel takes in PIL, also without transparency
            except OSError:
                if n >= len(b64):
                    raise
    except Exception:
        pass
    return UNKNOWN


def cost(raw):
    """Bytes that the pictures of a request will take when they are decoded, and the request itself"""
    n, todo = 0, [json.loads(raw)]
    while todo:
        x = todo.pop()
        if isinstance(x, list):
            todo += x
        elif isinstance(x, dict):
            if x.get('type') == 'base64' and isinstance(x.get('data'), str):
                n += size(x['data'])
            else:
                for k, v in x.items():
                    if k in ('image_url', 'url') and isinstance(v, str):
                        n += size(v.split(',', 1)[1]) if v.startswith('data:image') and ',' in v else UNKNOWN if v.startswith('http') else 0
                    elif isinstance(v, (list, dict)):
                        todo.append(v)
    return n + 3 * len(raw)


class Door:
    """ASGI middleware"""
    used, line, waited = 0, collections.deque(), 0

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope.get('method') != 'POST':
            return await self.app(scope, receive, send)
        parts, more = [], True
        while more:
            m = await receive()
            if m['type'] != 'http.request':
                return
            parts.append(m.get('body', b''))
            more = m.get('more_body')
        raw, first = b''.join(parts), True
        del parts
        n, later = 0, None
        if b'image' in raw:
            try:
                n = await asyncio.to_thread(cost, raw)
            except (ValueError, RecursionError):
                n = 0                                               # not JSON: the official code will say so
        if n:
            me = asyncio.get_running_loop().create_future()
            Door.line.append((me, n))
            Door.next()
            if not me.done():
                Door.waited += 1
                later = asyncio.ensure_future(receive())            # tells when the client hangs up
                try:
                    await asyncio.wait((me, later), return_when=asyncio.FIRST_COMPLETED)
                except asyncio.CancelledError:
                    later.cancel()
                    Door.leave(me, n)
                    raise
                if not me.done():
                    return Door.leave(me, n)

        async def get():
            nonlocal raw, first, later
            if first:
                first, b, raw = False, raw, b''
                return {'type': 'http.request', 'body': b, 'more_body': False}
            if later is not None:
                x, later = later, None
                return await x
            return await receive()
        try:
            await self.app(scope, get, send)
        finally:
            if later is not None:
                later.cancel()
            if n:
                Door.used -= n
                Door.next()

    @staticmethod
    def next():
        while Door.line and (not Door.used or Door.used + Door.line[0][1] <= LIMIT):
            me, n = Door.line.popleft()
            Door.used += n
            me.set_result(True)

    @staticmethod
    def leave(me, n):
        if me.done():                                               # it was let in at the same moment
            Door.used -= n
        else:
            Door.line.remove((me, n))
        Door.next()
