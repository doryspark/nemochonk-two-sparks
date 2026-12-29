#!/usr/bin/env python3
"""NemoChonk-422B Full-Featured Web Chat UI + Unbuffered Streaming Proxy + SQLite Store.
Pure Python 3.12 stdlib, zero external dependencies.
Uses loopback by default. This app saves conversations in SQLite.
"""
import http.client
import json
import mimetypes
import os
import sqlite3
import sys
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / 'static'
DB_PATH = Path(os.environ.get('NC422_UI_DB', str(BASE_DIR / 'chats.db')))
HOST = os.environ.get('NC422_UI_HOST', '127.0.0.1')
PORT = int(os.environ.get('NC422_UI_PORT', '8423'))
UPSTREAM_HOST = os.environ.get('NC422_UPSTREAM_HOST', '127.0.0.1')
UPSTREAM_PORT = int(os.environ.get('NC422_UPSTREAM_PORT', '8422'))

DB_LOCK = threading.Lock()


def init_db():
    with DB_LOCK:
        conn = sqlite3.connect(str(DB_PATH))
        conn.execute('''
            CREATE TABLE IF NOT EXISTS chats (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                data_json TEXT NOT NULL
            )
        ''')
        conn.commit()
        conn.close()


def db_list_chats():
    with DB_LOCK:
        conn = sqlite3.connect(str(DB_PATH))
        rows = conn.execute(
            'SELECT id, title, created_at, updated_at, length(data_json) FROM chats ORDER BY updated_at DESC'
        ).fetchall()
        conn.close()
    return [
        {'id': r[0], 'title': r[1], 'created_at': r[2], 'updated_at': r[3], 'size': r[4]}
        for r in rows
    ]


def db_get_chat(cid: str):
    with DB_LOCK:
        conn = sqlite3.connect(str(DB_PATH))
        row = conn.execute(
            'SELECT id, title, created_at, updated_at, data_json FROM chats WHERE id = ?', (cid,)
        ).fetchone()
        conn.close()
    if not row:
        return None
    data = json.loads(row[4])
    data.update({'id': row[0], 'title': row[1], 'created_at': row[2], 'updated_at': row[3]})
    return data


def db_save_chat(cid: str, title: str, data: dict):
    now = time.time()
    created = float(data.get('created_at') or now)
    payload = dict(data)
    payload['id'] = cid
    payload['title'] = title
    payload['created_at'] = created
    payload['updated_at'] = now
    raw = json.dumps(payload, ensure_ascii=False)
    with DB_LOCK:
        conn = sqlite3.connect(str(DB_PATH))
        conn.execute(
            '''INSERT INTO chats (id, title, created_at, updated_at, data_json)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET
                 title = excluded.title,
                 updated_at = excluded.updated_at,
                 data_json = excluded.data_json''',
            (cid, title, created, now, raw),
        )
        conn.commit()
        conn.close()
    return payload


def db_delete_chat(cid: str):
    with DB_LOCK:
        conn = sqlite3.connect(str(DB_PATH))
        conn.execute('DELETE FROM chats WHERE id = ?', (cid,))
        conn.commit()
        conn.close()


class ChatUIHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *args):
        sys.stderr.write(f'[chat-ui] {self.address_string()} {fmt % args}\n')
        sys.stderr.flush()

    def _send_bytes(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('Connection', 'close')
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, obj):
        self._send_bytes(code, json.dumps(obj, ensure_ascii=False).encode('utf-8'), 'application/json; charset=utf-8')

    def _read_body(self) -> bytes:
        n = int(self.headers.get('Content-Length', '0') or '0')
        if n <= 0:
            return b''
        if n > 256 * 1024 * 1024:
            raise ValueError('request body too large (>256MB)')
        return self.rfile.read(n)

    def _proxy_upstream(self, method: str, upstream_path: str, body: bytes | None = None):
        conn = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=7200)
        try:
            headers = {'Accept': self.headers.get('Accept', '*/*')}
            if body is not None:
                headers['Content-Type'] = self.headers.get('Content-Type', 'application/json')
                headers['Content-Length'] = str(len(body))
            conn.request(method, upstream_path, body=body, headers=headers)
            resp = conn.getresponse()
            ctype = resp.getheader('Content-Type', 'application/json; charset=utf-8')
            is_sse = 'text/event-stream' in ctype.lower()

            if is_sse:
                self.send_response(resp.status)
                self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
                self.send_header('Cache-Control', 'no-cache')
                self.send_header('X-Accel-Buffering', 'no')
                self.send_header('Connection', 'close')
                self.end_headers()
                # Unbuffered raw read loop so every SSE token flushes immediately
                # and client disconnect closes upstream immediately (instant cancel!)
                while True:
                    chunk = resp.read1(4096) if hasattr(resp, 'read1') else resp.read(256)
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        break
            else:
                data = resp.read()
                self._send_bytes(resp.status, data, ctype)
        except Exception as e:
            try:
                self._send_json(502, {'error': {'message': f'Upstream ({UPSTREAM_HOST}:{UPSTREAM_PORT}) error: {e}'}})
            except Exception:
                pass
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _serve_static(self, rel: str):
        clean = rel.lstrip('/') or 'index.html'
        target = (STATIC_DIR / clean).resolve()
        if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
            self._send_json(404, {'error': 'not found'})
            return
        ctype = mimetypes.guess_type(str(target))[0] or 'application/octet-stream'
        if ctype.startswith('text/') or ctype in ('application/javascript', 'application/json'):
            ctype += '; charset=utf-8'
        self._send_bytes(200, target.read_bytes(), ctype)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        p = parsed.path

        if p == '/api/health':
            self._proxy_upstream('GET', '/health')
            return
        if p == '/api/models':
            self._proxy_upstream('GET', '/v1/models')
            return
        if p == '/api/metrics':
            self._proxy_upstream('GET', '/metrics')
            return
        if p == '/api/config':
            self._send_json(200, {
                'upstream': f'http://{UPSTREAM_HOST}:{UPSTREAM_PORT}',
                'ui_host': f'http://{HOST}:{PORT}',
            })
            return
        if p == '/api/chats':
            self._send_json(200, {'chats': db_list_chats()})
            return
        if p.startswith('/api/chats/'):
            cid = urllib.parse.unquote(p[len('/api/chats/'):])
            chat = db_get_chat(cid)
            if not chat:
                self._send_json(404, {'error': 'chat not found'})
            else:
                self._send_json(200, chat)
            return

        if p == '/' or p == '/index.html':
            self._serve_static('index.html')
            return
        if p.startswith('/static/'):
            self._serve_static(p[len('/static/'):])
            return
        self._serve_static(p)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        p = parsed.path
        try:
            raw = self._read_body()
        except Exception as e:
            self._send_json(413, {'error': str(e)})
            return

        if p == '/api/v1/chat/completions':
            self._proxy_upstream('POST', '/v1/chat/completions', raw)
            return
        if p == '/api/v1/completions':
            self._proxy_upstream('POST', '/v1/completions', raw)
            return
        if p == '/api/chats':
            body = json.loads(raw.decode('utf-8')) if raw else {}
            cid = body.get('id') or ('chat_' + uuid.uuid4().hex[:12])
            title = str(body.get('title') or 'New chat')[:120]
            chat = db_save_chat(cid, title, body)
            self._send_json(200, chat)
            return
        if p == '/api/chats/import':
            body = json.loads(raw.decode('utf-8')) if raw else {}
            items = body if isinstance(body, list) else body.get('chats', [body])
            imported = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                cid = 'chat_' + uuid.uuid4().hex[:12]
                title = str(item.get('title') or 'Imported chat')[:120]
                imported.append(db_save_chat(cid, title, item)['id'])
            self._send_json(200, {'imported': imported})
            return

        self._send_json(404, {'error': 'not found'})

    def do_PUT(self):
        parsed = urllib.parse.urlparse(self.path)
        p = parsed.path
        if p.startswith('/api/chats/'):
            cid = urllib.parse.unquote(p[len('/api/chats/'):])
            try:
                raw = self._read_body()
                body = json.loads(raw.decode('utf-8')) if raw else {}
            except Exception as e:
                self._send_json(400, {'error': str(e)})
                return
            title = str(body.get('title') or 'New chat')[:120]
            chat = db_save_chat(cid, title, body)
            self._send_json(200, chat)
            return
        self._send_json(404, {'error': 'not found'})

    def do_DELETE(self):
        parsed = urllib.parse.urlparse(self.path)
        p = parsed.path
        if p.startswith('/api/chats/'):
            cid = urllib.parse.unquote(p[len('/api/chats/'):])
            db_delete_chat(cid)
            self._send_json(200, {'ok': True, 'id': cid})
            return
        self._send_json(404, {'error': 'not found'})


def main():
    init_db()
    srv = ThreadingHTTPServer((HOST, PORT), ChatUIHandler)
    srv.daemon_threads = True
    sys.stderr.write(
        f'[chat-ui] NemoChonk-422B Web Chat Studio listening on http://{HOST}:{PORT}/ '
        f'(upstream http://{UPSTREAM_HOST}:{UPSTREAM_PORT})\n'
    )
    sys.stderr.flush()
    srv.serve_forever()


if __name__ == '__main__':
    main()
