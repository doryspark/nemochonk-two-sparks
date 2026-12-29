"""The way to the engine on Spark 1: one SSH login that stays open and runs a small helper there (the login may only run commands, it may not forward ports; the API before R10 logged in anew for every
request). The helper talks to the engine's local port for all requests at once, puts files into /dev/shm for the engine and takes them away again, also when this side dies.
NC422_ENGINE=tcp:PORT:DIR runs the same helper on this machine (tests)."""
import asyncio, collections, json, os, shlex, struct, sys, uuid

HEAD = struct.Struct('<cIQ')
HELPER = r'''
import os, socket, struct, sys, threading, time
port, base = int(sys.argv[1]), sys.argv[2]; i, o, mine, con, lock = sys.stdin.buffer, sys.stdout.buffer, set(), {}, threading.Lock(); H = struct.Struct('<cIQ')
def out(op, a, data=b''):
    with lock: o.write(H.pack(op, a, len(data)) + data); o.flush()
def get(n):
    b = i.read(n)
    if len(b) != n: raise EOFError
    return b
def talk(a, req):
    s = con[a]
    try:
        s.connect(('127.0.0.1', port)); s.sendall(req)
        while True:
            b = s.recv(1 << 18)
            if not b: break
            out(b'r', a, b)
    except OSError: pass
    s.close(); con.pop(a, None)
    try: out(b'e', a)
    except OSError: os._exit(0)
def path(n):
    if not n.startswith('nc422_api_') or '/' in n: raise EOFError
    return os.path.join(base, n)
seen = [time.monotonic()]
def gone():      # the other side says something every 10 s. Not for 90 s: its computer or the network is gone (SSH itself would notice after a quarter of an hour). Ending closes all connections, so the engine stops their work.
    while time.monotonic() - seen[0] < 90: time.sleep(5)
    for f in list(mine):
        try: os.unlink(f)
        except OSError: pass
    os._exit(0)
threading.Thread(target=gone, daemon=True).start(); out(b'+', 0)
try:
    while True:
        op, a, n = H.unpack(get(13)); seen[0] = time.monotonic()
        if op == b'o':
            con[a] = socket.socket(); con[a].setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); threading.Thread(target=talk, args=(a, get(n)), daemon=True).start()
        elif op == b'c':
            s = con.get(a)
            if s:
                try: s.shutdown(socket.SHUT_RDWR)
                except OSError: pass
        elif op == b'w':
            f = path(get(a).decode()); data = get(n)
            try:
                with os.fdopen(os.open(f, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as h: mine.add(f); h.write(data)
                out(b'w', 1)
            except OSError: out(b'w', 0)
        elif op == b'd':
            f = path(get(a).decode()); mine.discard(f)
            try: os.unlink(f)
            except OSError: pass
except (EOFError, OSError): pass
finally:
    for f in mine:
        try: os.unlink(f)
        except OSError: pass
    os._exit(0)
'''


class Link:
    def __init__(self):
        where = os.environ.get('NC422_ENGINE', 'spark')
        self.local = where.split(':', 2) if where.startswith('tcp:') else None
        self.proc, self.task, self.up, self.lock, self.files, self.open_, self.count, self.wrote = None, None, asyncio.Event(), asyncio.Lock(), asyncio.Lock(), {}, 0, collections.deque()      # wrote: files on their way; the answers come in the same order

    def start(self):
        if self.task is None:
            self.task = asyncio.get_running_loop().create_task(self._keep())
            self.pulse = asyncio.get_running_loop().create_task(self._beat())

    async def _beat(self):
        while True:
            await asyncio.sleep(10)
            try:
                await self._send(b'h', 0)
            except (ConnectionError, OSError):
                pass

    def _cmd(self):
        if self.local:
            return [sys.executable, '-S', '-E', '-u', '-c', HELPER, self.local[1], self.local[2]]
        import importlib.util
        s = importlib.util.spec_from_file_location('nc422_spark', os.environ.get('NC422_SPARK_PY', os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../scripts/spark.py')))
        m = importlib.util.module_from_spec(s)
        s.loader.exec_module(m)
        return m.ssh_cmd(1) + [f'test "$(hostname -s)" = {m.NAME[1]} && umask 077 && exec python3 -S -E -u -c {shlex.quote(HELPER)} 18422 /dev/shm']

    async def _keep(self):
        wait = 1
        while True:
            try:
                self.proc = p = await asyncio.create_subprocess_exec(*self._cmd(), stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, limit=1 << 22)
                while True:
                    op, a, n = HEAD.unpack(await p.stdout.readexactly(13))
                    data = await p.stdout.readexactly(n) if n else b''
                    if op == b'r':
                        if a in self.open_:
                            self.open_[a].feed_data(data)
                    elif op == b'e':
                        if r := self.open_.pop(a, None):
                            r.feed_eof()
                    elif op == b'w':
                        if self.wrote and not (f := self.wrote.popleft()).done():
                            f.set_result(a == 1)
                    elif op == b'+':
                        self.up.set()
                        wait = 1
            except asyncio.CancelledError:
                self._down()
                raise
            except (OSError, asyncio.IncompleteReadError, AssertionError) as e:
                print(f'[nc422] the way to the Spark is closed: {type(e).__name__}', file=sys.stderr, flush=True)
            self._down()
            await asyncio.sleep(wait)
            wait = min(30, wait * 2)

    def _down(self):
        self.up.clear()
        for r in self.open_.values():
            r.feed_eof()
        self.open_.clear()
        while self.wrote:
            if not (f := self.wrote.popleft()).done():
                f.set_result(False)
        if self.proc is not None and self.proc.returncode is None:
            try:
                self.proc.kill()
            except ProcessLookupError:
                pass

    def stop(self):
        if self.task is not None:
            self.task.cancel()
            self.pulse.cancel()
        self._down()

    async def _send(self, op, a, *data):
        async with self.lock:
            if not self.up.is_set():
                raise ConnectionError('no way to the engine')
            w = self.proc.stdin
            w.write(HEAD.pack(op, a, len(data[-1]) if data and op != b'd' else 0))
            for d in data:
                w.write(d)
            await w.drain()

    async def open(self, req: dict, timeout=20):
        """Sends one request to the engine -> (reader of its answer lines, object whose close() ends the request)"""
        await asyncio.wait_for(self.up.wait(), timeout)
        self.count = a = self.count % 0x7fffffff + 1
        r = self.open_[a] = asyncio.StreamReader(limit=1 << 24)
        await self._send(b'o', a, (json.dumps(req, separators=(',', ':')) + '\n').encode())
        return r, Conn(self, a)

    async def status(self, timeout=8):
        r, w = await self.open({'op': 'status'}, timeout)
        try:
            return json.loads(await asyncio.wait_for(r.readline(), timeout) or b'{}')
        finally:
            w.close()

    async def put(self, data: bytes, ext: str) -> str:
        """A new file for the engine; the name the engine will find it under"""
        name = f'nc422_api_{uuid.uuid4().hex}.{ext}'
        await asyncio.wait_for(self.up.wait(), 20)
        try:
            async with self.files:                                  # one file at a time
                n = name.encode()
                async with self.lock:
                    if not self.up.is_set():
                        raise ConnectionError('no way to the engine')
                    self.wrote.append(done := asyncio.get_running_loop().create_future())
                    for d in (HEAD.pack(b'w', len(n), len(data)), n, data):
                        self.proc.stdin.write(d)
                    await self.proc.stdin.drain()
                if not await done:
                    raise OSError('the engine host did not take the file')
        except asyncio.CancelledError:                              # the file may be there already
            asyncio.get_running_loop().create_task(self.drop(['/dev/shm/' + name]))
            raise
        return '/dev/shm/' + name

    async def drop(self, names):
        for name in names:
            n = name[9:].encode()
            try:
                await self._send(b'd', len(n), n)
            except (ConnectionError, OSError):
                pass                                                # the helper is gone and has taken the files with it


class Conn:
    def __init__(self, link, a):
        self.link, self.a = link, a

    def close(self):
        if self.link.open_.pop(self.a, None) is not None:           # not at its end yet: hang up, then the engine stops
            asyncio.get_running_loop().create_task(self._hang_up())

    async def _hang_up(self):
        try:
            await self.link._send(b'c', self.a)
        except (ConnectionError, OSError):
            pass
