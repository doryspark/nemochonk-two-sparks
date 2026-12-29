#!/usr/bin/env python3
"""Local-only R05 research adapter. See docs/r05.md."""
import base64, hashlib, io, json, os, shlex, subprocess, sys, threading, time, urllib.request, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'control'))
import spark

from mistral_common.tokens.tokenizers.mistral import (
    MistralTokenizer, TokenizerVersion, Tekkenizer, InstructTokenizerV15,
    get_normalizer, get_validator, ValidationMode,
)
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
from mistral_common.tokens.tokenizers.model_settings_builder import ModelSettingsBuilder
from mistral_common.tokens.tokenizers.multimodal import ImageConfig, ImageEncoder, SpecialImageIDs
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.messages import (
    SystemMessage, UserMessage, AssistantMessage, ToolMessage,
)
from mistral_common.protocol.instruct.chunk import TextChunk, ImageChunk
from mistral_common.protocol.instruct.tool_calls import Tool, Function, ToolCall, FunctionCall
import mistral_common.tokens.tokenizers.image as _mc_img

MODEL_ID = 'NemoChonk-Flash-422B-A24B-Preview'
API_VERSION = 'r05-api-v5.0'
TEK_SHA = '27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c'
TEK_LOCAL = Path(os.environ.get('NC422_TOKENIZER', Path(__file__).resolve().parents[1] / 'meta/tekken.json'))
HOST = '127.0.0.1'
PORT = int(os.environ.get('NC422_API_PORT', '8422'))

# Official Mistral V15 reasoning_effort values from tekken.json model_settings_builder
VALID_EFFORTS = ('low', 'high', 'max')
DEFAULT_EFFORT = 'high'

# Mistral V15 Special Token IDs (verified from tekken.json)
TOK_BOS = 1
TOK_EOS = 2
TOK_TOOL_CALLS = 9
TOK_IMG = 10
TOK_ARGS = 32
TOK_CALL_ID = 33
TOK_THINK_OPEN = 34
TOK_THINK_CLOSE = 35
TOK_SETTINGS_OPEN = 36
TOK_SETTINGS_CLOSE = 37


def _pil_transform_image(image: Image.Image, new_size: tuple[int, int]) -> np.ndarray:
    rgb = _mc_img._convert_to_rgb(image)
    if rgb.size != new_size:
        rgb = rgb.resize(new_size, Image.Resampling.BICUBIC)
    return _mc_img.normalize(np.array(rgb, dtype=np.float32), _mc_img.DATASET_MEAN, _mc_img.DATASET_STD)


_mc_img.transform_image = _pil_transform_image


def load_pil_from_url(url: str) -> Image.Image:
    if url.startswith('data:'):
        _, b64 = url.split(',', 1)
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert('RGB')
    raise ValueError('Only embedded image data URIs are supported')


def normalize_reasoning_effort(raw_effort) -> tuple[str, str | None]:
    """Validate and normalize reasoning_effort per official tekken.json (low/high/max, default high).
    Maps legacy 'medium' -> 'high' and returns (effective_effort, mapped_from_or_none).
    Raises ValueError on any other unknown value.
    """
    if raw_effort is None or (isinstance(raw_effort, str) and raw_effort.strip() == ''):
        return DEFAULT_EFFORT, None
    if not isinstance(raw_effort, str):
        raise ValueError(f"Invalid reasoning_effort type: expected string in {list(VALID_EFFORTS)}")
    val = raw_effort.strip().lower()
    if val in VALID_EFFORTS:
        return val, None
    if val == 'medium':
        return 'high', 'medium'
    raise ValueError(
        f"Unsupported reasoning_effort={raw_effort!r}. Supported values are: {list(VALID_EFFORTS)} "
        f"(legacy alias 'medium' is mapped to 'high')."
    )


class V15TokenizerFull:
    def __init__(self):
        raw = TEK_LOCAL.read_bytes()
        if hashlib.sha256(raw).hexdigest() != TEK_SHA:
            raise RuntimeError('tekken.json SHA-256 mismatch')
        tek = json.loads(raw)
        c = tek['config']
        v = TokenizerVersion(c['version'])
        settings = tek['model_settings_builder']['reasoning_effort']
        # Verify official values from tekken.json match VALID_EFFORTS
        assert list(settings['values']) == list(VALID_EFFORTS), f"Unexpected tekken values: {settings}"
        assert settings['default'] == DEFAULT_EFFORT, f"Unexpected tekken default: {settings}"
        # Installed mistral_common pydantic enum only accepts ['none', 'high']; we validate officially
        # and patch the exact [MODEL_SETTINGS] JSON payload after encoding.
        builder = ModelSettingsBuilder.model_validate({'reasoning_effort': dict(settings, values=['high'])})
        img_cfg = ImageConfig(image_patch_size=14, max_image_size=1540, spatial_merge_size=2)
        self.tok = Tekkenizer(
            vocab=tek['vocab'], special_tokens=tek['special_tokens'], pattern=c['pattern'],
            vocab_size=c['default_vocab_size'], num_special_tokens=c['default_num_special_tokens'],
            version=v, model_settings_builder=builder, image_config=img_cfg,
        )
        img_enc = ImageEncoder(img_cfg, SpecialImageIDs(img=10, img_break=12, img_end=13))
        self.api = MistralTokenizer(
            InstructTokenizerV15(self.tok, image_encoder=img_enc),
            get_validator(v, ValidationMode.test),
            get_normalizer(v, builder),
        )
        self.eos = self.tok.eos_id

    def _patch_settings(self, ids: list[int], effort: str) -> list[int]:
        if TOK_SETTINGS_OPEN not in ids or TOK_SETTINGS_CLOSE not in ids:
            raise RuntimeError('Encoded V15 prompt missing [MODEL_SETTINGS] delimiters')
        a, b = ids.index(TOK_SETTINGS_OPEN), ids.index(TOK_SETTINGS_CLOSE)
        enc_high = self.tok.encode(json.dumps({'reasoning_effort': 'high'}, ensure_ascii=False, sort_keys=True), bos=False, eos=False)
        if ids[a + 1:b] != enc_high:
            raise RuntimeError('Unexpected [MODEL_SETTINGS] payload from base encoder')
        if effort == 'high':
            return ids
        enc_eff = self.tok.encode(json.dumps({'reasoning_effort': effort}, ensure_ascii=False, sort_keys=True), bos=False, eos=False)
        return ids[:a + 1] + enc_eff + ids[b:]

    def encode_chat_openai(self, body: dict):
        """Convert OpenAI chat completion request -> (token_ids, images, effort, mapped_from, structured_mode)."""
        raw_msgs = body['messages']
        if not isinstance(raw_msgs, list) or not raw_msgs:
            raise ValueError('messages must be a non-empty list')
        effort, mapped_from = normalize_reasoning_effort(body.get('reasoning_effort'))

        # Response format (json_object / json_schema) — prompt-guided (honestly annotated in metadata)
        resp_fmt = body.get('response_format')
        json_sys_hint = None
        structured_mode = None
        if isinstance(resp_fmt, dict):
            rtype = resp_fmt.get('type')
            if rtype == 'json_object':
                structured_mode = 'prompt_guided_json_object'
                json_sys_hint = 'You MUST output ONLY a single valid JSON object with no markdown fences and no surrounding prose.'
            elif rtype == 'json_schema':
                structured_mode = 'prompt_guided_json_schema'
                js = resp_fmt.get('json_schema', {})
                schema = js.get('schema', js)
                json_sys_hint = (
                    'You MUST output ONLY a single valid JSON value strictly conforming to this JSON Schema '
                    '(no markdown fences, no commentary):\n' + json.dumps(schema, ensure_ascii=False)
                )
            elif rtype not in (None, 'text'):
                raise ValueError(f"Unsupported response_format.type={rtype!r}")

        tool_choice = body.get('tool_choice', 'auto')
        raw_tools = body.get('tools') or []
        mc_tools = None
        if raw_tools and tool_choice != 'none':
            mc_tools = []
            for t in raw_tools:
                fn = t.get('function', t)
                mc_tools.append(Tool(function=Function(
                    name=fn['name'],
                    description=fn.get('description', ''),
                    parameters=fn.get('parameters', {'type': 'object', 'properties': {}}),
                )))
            if isinstance(tool_choice, dict) and tool_choice.get('type') == 'function':
                fname = tool_choice.get('function', {}).get('name', '')
                if fname:
                    extra = f'You MUST call the function `{fname}` using tool calling.'
                    json_sys_hint = (json_sys_hint + '\n' + extra) if json_sys_hint else extra
            elif tool_choice == 'required':
                extra = 'You MUST respond with at least one tool call from the available tools.'
                json_sys_hint = (json_sys_hint + '\n' + extra) if json_sys_hint else extra

        mc_msgs = []
        injected_hint = False
        for m in raw_msgs:
            role = m.get('role', 'user')
            content = m.get('content')
            if role in ('system', 'developer'):
                txt = content if isinstance(content, str) else '\n'.join(
                    c.get('text', '') for c in (content or []) if isinstance(c, dict)
                )
                if json_sys_hint and not injected_hint:
                    txt = txt + '\n\n' + json_sys_hint
                    injected_hint = True
                mc_msgs.append(SystemMessage(content=txt))
            elif role == 'user':
                if isinstance(content, list):
                    chunks = []
                    for c in content:
                        ctype = c.get('type')
                        if ctype == 'text':
                            chunks.append(TextChunk(text=c.get('text', '')))
                        elif ctype == 'image_url':
                            iu = c.get('image_url', {})
                            url = iu.get('url', '') if isinstance(iu, dict) else str(iu)
                            chunks.append(ImageChunk(image=load_pil_from_url(url)))
                        else:
                            raise ValueError(f"Unsupported user content chunk type: {ctype!r}")
                    mc_msgs.append(UserMessage(content=chunks))
                else:
                    mc_msgs.append(UserMessage(content=str(content or '')))
            elif role == 'assistant':
                tcs = m.get('tool_calls')
                mc_tcs = None
                if tcs:
                    mc_tcs = []
                    for tc in tcs:
                        fn = tc.get('function', {})
                        args = fn.get('arguments', '{}')
                        if not isinstance(args, str):
                            args = json.dumps(args, ensure_ascii=False)
                        cid = str(tc.get('id', 'call00001'))
                        mc_tcs.append(ToolCall(id=cid, function=FunctionCall(name=fn['name'], arguments=args)))
                mc_msgs.append(AssistantMessage(content=content if content else None, tool_calls=mc_tcs))
            elif role == 'tool':
                txt = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
                mc_msgs.append(ToolMessage(
                    name=m.get('name', 'tool'),
                    tool_call_id=str(m.get('tool_call_id', 'call00001')),
                    content=txt,
                ))
            else:
                raise ValueError(f"Unsupported message role: {role!r}")

        if json_sys_hint and not injected_hint:
            mc_msgs.insert(0, SystemMessage(content=json_sys_hint))

        req = ChatCompletionRequest(messages=mc_msgs, tools=mc_tools, reasoning_effort='high')
        enc = self.api.encode_chat_completion(req)
        ids = self._patch_settings(list(enc.tokens), effort)
        images = [np.ascontiguousarray(im, dtype=np.float32) for im in (enc.images or [])]
        return ids, images, effort, mapped_from, structured_mode

    def encode_raw(self, prompt: str) -> list[int]:
        return list(self.tok.encode(prompt, bos=True, eos=False))

    def decode(self, ids: list[int], keep_special: bool = False) -> str:
        policy = SpecialTokenPolicy.KEEP if keep_special else SpecialTokenPolicy.IGNORE
        return self.api.decode(ids, special_token_policy=policy)


def parse_v15_output(tok: V15TokenizerFull, gen_ids: list[int]):
    """Parse raw V15 generated token IDs into (reasoning_content, content, tool_calls, think_count, formal_count)."""
    reasoning_ids = []
    content_ids = []
    tool_calls = []

    i = 0
    n = len(gen_ids)
    if i < n and gen_ids[i] == TOK_THINK_OPEN:
        i += 1
        while i < n and gen_ids[i] != TOK_THINK_CLOSE:
            if gen_ids[i] == TOK_EOS:
                break
            reasoning_ids.append(gen_ids[i])
            i += 1
        if i < n and gen_ids[i] == TOK_THINK_CLOSE:
            i += 1

    while i < n:
        if gen_ids[i] == TOK_TOOL_CALLS:
            i += 1
            name_ids = []
            while i < n and gen_ids[i] not in (TOK_ARGS, TOK_CALL_ID, TOK_TOOL_CALLS, TOK_EOS):
                name_ids.append(gen_ids[i])
                i += 1
            call_id = None
            if i < n and gen_ids[i] == TOK_CALL_ID:
                i += 1
                cid_ids = []
                while i < n and gen_ids[i] not in (TOK_ARGS, TOK_TOOL_CALLS, TOK_EOS):
                    cid_ids.append(gen_ids[i])
                    i += 1
                call_id = tok.decode(cid_ids, keep_special=False).strip()
            args_ids = []
            if i < n and gen_ids[i] == TOK_ARGS:
                i += 1
                while i < n and gen_ids[i] not in (TOK_TOOL_CALLS, TOK_EOS):
                    args_ids.append(gen_ids[i])
                    i += 1
            fname = tok.decode(name_ids, keep_special=False).strip()
            fargs = tok.decode(args_ids, keep_special=False).strip() or '{}'
            if not call_id:
                call_id = 'call_' + uuid.uuid4().hex[:9]
            tool_calls.append({
                'id': call_id,
                'type': 'function',
                'function': {'name': fname, 'arguments': fargs},
            })
        elif gen_ids[i] == TOK_EOS:
            break
        else:
            content_ids.append(gen_ids[i])
            i += 1

    reasoning = tok.decode(reasoning_ids, keep_special=False) if reasoning_ids else ''
    content = tok.decode(content_ids, keep_special=False) if content_ids else ''
    return reasoning, content, tool_calls, len(reasoning_ids), len(content_ids)


_SSH_LAUNCH_LOCK = threading.Lock()
_LAST_SSH_LAUNCH = 0.0


def open_spark_rpc(req_obj: dict, connect_timeout: int = 10):
    global _LAST_SSH_LAUNCH
    payload = (json.dumps(req_obj, separators=(',', ':')) + '\n').encode()
    py_bridge = (
        f"import socket, sys\n"
        f"s = socket.create_connection(('127.0.0.1', 18422), timeout={int(connect_timeout)})\n"
        f"s.settimeout(None)\n"
        f"s.sendall(sys.stdin.buffer.read())\n"
        f"f = s.makefile('rb')\n"
        f"for line in f:\n"
        f"    sys.stdout.buffer.write(line)\n"
        f"    sys.stdout.buffer.flush()\n"
        f"s.close()\n"
    )
    # Pace concurrent SSH handshakes (<= 1 every 45 ms) so bursts >= 10 never trigger sshd MaxStartups (10:30:100)!
    with _SSH_LAUNCH_LOCK:
        now = time.monotonic()
        wait = 0.045 - (now - _LAST_SSH_LAUNCH)
        if wait > 0:
            time.sleep(wait)
        _LAST_SSH_LAUNCH = time.monotonic()
    proc = subprocess.Popen(
        spark.ssh_cmd(1) + ['python3 -u -c ' + shlex.quote(py_bridge)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    proc.stdin.write(payload)
    proc.stdin.close()
    return proc


def query_engine_status_fast(timeout_s: float = 4.0) -> tuple[dict | None, str | None]:
    """Non-blocking-bounded status probe against Spark 1 engine."""
    payload = (json.dumps({'op': 'status'}, separators=(',', ':')) + '\n').encode()
    py_bridge = (
        "import socket, sys\n"
        "s = socket.create_connection(('127.0.0.1', 18422), timeout=3)\n"
        "s.settimeout(3)\n"
        "s.sendall(sys.stdin.buffer.read())\n"
        "f = s.makefile('rb')\n"
        "line = f.readline()\n"
        "sys.stdout.buffer.write(line)\n"
        "sys.stdout.buffer.flush()\n"
        "s.close()\n"
    )
    try:
        p = subprocess.run(
            spark.ssh_cmd(1) + ['python3 -u -c ' + shlex.quote(py_bridge)],
            input=payload, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=timeout_s,
        )
        if p.returncode != 0 or not p.stdout:
            return None, (f'engine status unavailable (rc={p.returncode})')
        return json.loads(p.stdout.splitlines()[0].decode()), None
    except subprocess.TimeoutExpired:
        return None, 'timeout'
    except Exception as e:
        return None, type(e).__name__


def check_stop_strings(text: str, stops: list[str]) -> tuple[bool, str]:
    earliest = -1
    for s in stops:
        idx = text.find(s)
        if idx != -1 and (earliest == -1 or idx < earliest):
            earliest = idx
    if earliest != -1:
        return True, text[:earliest]
    return False, text


def safe_stream_prefix_len(text: str, stops: list[str]) -> int:
    """Return max length of text guaranteed not to be a partial prefix of any stop string."""
    if not stops:
        return len(text)
    max_hold = 0
    for s in stops:
        m = min(len(s) - 1, len(text))
        for k in range(m, 0, -1):
            if text.endswith(s[:k]):
                if k > max_hold:
                    max_hold = k
                break
    return len(text) - max_hold


TOK = None
MAX_CONCURRENT = max(1, min(16, int(os.environ.get('NC422_MAX_CONCURRENT', '1'))))
GEN_SEM = threading.Semaphore(MAX_CONCURRENT)
VISION_LOCK = threading.Lock()
STATE_LOCK = threading.Lock()
STATE = {
    'queue_depth': 0,
    'active_in_flight': 0,
    'max_concurrent': MAX_CONCURRENT,
    'busy': False,
    'active_phase': 'idle',
    'active_req_start_ts': None,
    'prefill_done': 0,
    'prefill_total': 0,
    'active_generated': 0,
    'last_engine_heartbeat_ts': None,
    'last_engine_status': None,
    'last_engine_status_ts': None,
    'engine_reachable': None,
    'engine_id': None,
    'supports_multi_image': False,
}
METRICS = {
    'requests_total': 0,
    'requests_cancelled': 0,
    'errors_total': 0,
    'tokens_generated': 0,
    'last_decode_tok_s': 0.0,
    'last_ttft_ms': 0.0,
    'legacy_effort_medium_mapped_total': 0,
    'mtp_fallbacks_total': 0,
}


def _note_heartbeat(engine_st: dict | None = None):
    now = time.time()
    with STATE_LOCK:
        STATE['last_engine_heartbeat_ts'] = now
        STATE['engine_reachable'] = True
        if engine_st is not None:
            STATE['last_engine_status'] = engine_st
            STATE['last_engine_status_ts'] = now
            eid = engine_st.get('engine', '')
            STATE['engine_id'] = eid
            STATE['supports_multi_image'] = bool(engine_st.get('multi_image', False) or ('r05-v5' in eid))


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *args):
        pass

    def _cors_headers(self):
        self.send_header('Cache-Control', 'no-store')

    def _send_json(self, code: int, obj: dict):
        body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self._cors_headers()
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors_headers()
        self.send_header('Content-Length', '0')
        self.end_headers()

    def do_GET(self):
        path = self.path.split('?', 1)[0]
        if path == '/health':
            st, err = query_engine_status_fast(timeout_s=4.0)
            now = time.time()
            if st is not None and st.get('ready'):
                _note_heartbeat(st)
                with STATE_LOCK:
                    qd = STATE['queue_depth']
                    busy = bool(STATE['busy'] or st.get('busy', False))
                    phase = st.get('phase') or STATE['active_phase']
                    req_age = round(now - STATE['active_req_start_ts'], 2) if STATE['active_req_start_ts'] else 0.0
                    hb_ts = STATE['last_engine_heartbeat_ts']
                resp = {
                    'status': 'busy' if busy else 'ok',
                    'api_version': API_VERSION,
                    'model': MODEL_ID,
                    'ready': True,
                    'busy': busy,
                    'active_phase': phase,
                    'active_req_age_s': req_age,
                    'queue_depth': qd,
                    'engine_reachable': True,
                    'stats_fresh': True,
                    'stats_age_s': round(st.get('peer_stats_age_ms', 0.0) / 1000.0, 3),
                    'last_heartbeat_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(hb_ts)) if hb_ts else None,
                    'heartbeat_age_s': round(now - hb_ts, 3) if hb_ts else None,
                    **st,
                    "api_max_concurrent": MAX_CONCURRENT,
                }
                self._send_json(200, resp)
                return

            # Engine status RPC failed or timed out
            with STATE_LOCK:
                busy = STATE['busy']
                qd = STATE['queue_depth']
                phase = STATE['active_phase']
                hb_ts = STATE['last_engine_heartbeat_ts']
                last_st = STATE['last_engine_status']
                last_st_ts = STATE['last_engine_status_ts']
                req_age = round(now - STATE['active_req_start_ts'], 2) if STATE['active_req_start_ts'] else 0.0
                pf_done = STATE['prefill_done']
                pf_tot = STATE['prefill_total']
                act_gen = STATE['active_generated']

            hb_age = (now - hb_ts) if hb_ts else None
            # Only consider alive-while-busy if status timed out (not connection refused) AND heartbeat is recent (< 30s)
            if err == 'timeout' and busy and hb_age is not None and hb_age < 30.0:
                resp = {
                    'status': 'busy',
                    'api_version': API_VERSION,
                    'model': MODEL_ID,
                    'ready': True,
                    'busy': True,
                    'active_phase': phase,
                    'active_req_age_s': req_age,
                    'prefill_done': pf_done,
                    'prefill_total': pf_tot,
                    'active_generated': act_gen,
                    'queue_depth': qd,
                    'engine_reachable': True,
                    'stats_fresh': False,
                    'stats_age_s': round(now - last_st_ts, 2) if last_st_ts else None,
                    'last_heartbeat_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(hb_ts)),
                    'heartbeat_age_s': round(hb_age, 2),
                    'note': 'engine busy handling request; reporting cached engine stats',
                }
                if isinstance(last_st, dict):
                    for k in ('engine', 'rdma', 'verified_keys', 'kv_capacity_tokens', 'node1', 'node2'):
                        if k in last_st:
                            resp[k] = last_st[k]
                self._send_json(200, resp)
            else:
                with STATE_LOCK:
                    STATE['engine_reachable'] = False
                self._send_json(503, {
                    'status': 'error',
                    'api_version': API_VERSION,
                    'model': MODEL_ID,
                    'ready': False,
                    'busy': busy,
                    'queue_depth': qd,
                    'engine_reachable': False,
                    'error': err or 'engine_unreachable',
                    'last_heartbeat_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(hb_ts)) if hb_ts else None,
                    'heartbeat_age_s': round(hb_age, 2) if hb_age is not None else None,
                })
        elif path == '/v1/models':
            with STATE_LOCK:
                multi_img = STATE['supports_multi_image']
            self._send_json(200, {
                'object': 'list',
                'data': [{
                    'id': MODEL_ID, 'object': 'model', 'created': 1734700000,
                    'owned_by': 'local-r05-dual-spark',
                    'max_model_len': 262144,
                    'reasoning_effort_values': list(VALID_EFFORTS),
                    'reasoning_effort_default': DEFAULT_EFFORT,
                    'capabilities': {
                        'reasoning': True, 'tool_calling': True, 'vision': True,
                        'multi_image': multi_img, 'json_schema': 'prompt_guided',
                        'streaming': True, 'prefix_caching': True, 'mtp': True,
                    },
                }],
            })
        elif path == '/metrics':
            now = time.time()
            with STATE_LOCK:
                qd = STATE['queue_depth']
                busy = 1 if STATE['busy'] else 0
                reach = 1 if STATE['engine_reachable'] else (0 if STATE['engine_reachable'] is False else -1)
                hb_age = round(now - STATE['last_engine_heartbeat_ts'], 3) if STATE['last_engine_heartbeat_ts'] else -1.0
            lines = [
                f"nc422_requests_total {METRICS['requests_total']}",
                f"nc422_requests_cancelled {METRICS['requests_cancelled']}",
                f"nc422_errors_total {METRICS['errors_total']}",
                f"nc422_tokens_generated {METRICS['tokens_generated']}",
                f"nc422_last_decode_tok_s {METRICS['last_decode_tok_s']:.3f}",
                f"nc422_last_ttft_ms {METRICS['last_ttft_ms']:.1f}",
                f"nc422_queue_depth {qd}",
                f"nc422_busy {busy}",
                f"nc422_engine_reachable {reach}",
                f"nc422_last_heartbeat_age_s {hb_age:.3f}",
                f"nc422_legacy_effort_medium_mapped_total {METRICS['legacy_effort_medium_mapped_total']}",
                f"nc422_mtp_fallbacks_total {METRICS['mtp_fallbacks_total']}",
            ]
            body = ('\n'.join(lines) + '\n').encode('utf-8')
            self.send_response(200)
            self._cors_headers()
            self.send_header('Content-Type', 'text/plain; version=0.0.4')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self._send_json(404, {'error': {'message': 'not found', 'type': 'invalid_request_error'}})

    def do_POST(self):
        path = self.path.split('?', 1)[0]
        if path not in ('/v1/chat/completions', '/v1/completions'):
            self._send_json(404, {'error': {'message': 'not found', 'type': 'invalid_request_error'}})
            return

        is_chat = (path == '/v1/chat/completions')
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if self.headers.get('Origin') or self.headers.get_content_type() != 'application/json':
                self.close_connection = True
                self._send_json(403, {'error': {'message': 'Use a local JSON client'}})
                return
            if not 0 < length <= 32 * 1024 * 1024:
                self.close_connection = True
                self._send_json(413, {'error': {'message': 'Invalid request size'}})
                return
            body = json.loads(self.rfile.read(length).decode('utf-8'))
            max_tokens = int(body.get('max_completion_tokens', body.get('max_tokens', 1024)))
            if max_tokens < 1 or max_tokens > 65536:
                raise ValueError('max_tokens must be between 1 and 65536')
            stream = bool(body.get('stream', False))
            include_usage = bool((body.get('stream_options') or {}).get('include_usage', True))
            temperature = float(body.get('temperature', 0.0))
            if temperature < 0.0:
                raise ValueError('temperature must be >= 0')
            top_p = float(body.get('top_p', 1.0))
            if not (0.0 < top_p <= 1.0):
                raise ValueError('top_p must be in (0, 1]')
            top_k = int(body.get('top_k', 0))
            if top_k < 0:
                raise ValueError('top_k must be >= 0')
            min_p = float(body.get('min_p', 0.0))
            if not (0.0 <= min_p <= 1.0):
                raise ValueError('min_p must be in [0, 1]')
            rep_pen = float(body.get('repetition_penalty', 1.0))
            if rep_pen <= 0.0:
                raise ValueError('repetition_penalty must be > 0')
            pres_pen = float(body.get('presence_penalty', 0.0))
            freq_pen = float(body.get('frequency_penalty', 0.0))
            seed = int(body.get('seed', int(time.time() * 1000) & 0x7fffffff))
            use_mtp = bool(body.get('mtp', True))
            use_prefix = bool(body.get('prefix_cache', False))
            raw_stop = body.get('stop')
            stops = [raw_stop] if isinstance(raw_stop, str) and raw_stop else (
                [s for s in raw_stop if isinstance(s, str) and s] if isinstance(raw_stop, list) else []
            )

            images = []
            effort = None
            mapped_from = None
            structured_mode = None
            if is_chat:
                prompt_ids, images, effort, mapped_from, structured_mode = TOK.encode_chat_openai(body)
            else:
                prompt_val = body.get('prompt', '')
                if isinstance(prompt_val, list):
                    prompt_val = prompt_val[0] if prompt_val else ''
                prompt_ids = TOK.encode_raw(str(prompt_val))
            if len(prompt_ids) + max_tokens + 8 > 1048576:
                raise ValueError('Request exceeds the engine page table')
        except Exception as e:
            METRICS['errors_total'] += 1
            self._send_json(400, {'error': {'message': f'bad request: {type(e).__name__}', 'type': 'invalid_request_error'}})
            return

        if mapped_from == 'medium':
            METRICS['legacy_effort_medium_mapped_total'] += 1

        # Refresh engine capability if unknown
        with STATE_LOCK:
            eid = STATE['engine_id']
            multi_img_ok = STATE['supports_multi_image']
        if eid is None:
            st0, _ = query_engine_status_fast(timeout_s=3.0)
            if st0:
                _note_heartbeat(st0)
                with STATE_LOCK:
                    eid = STATE['engine_id']
                    multi_img_ok = STATE['supports_multi_image']

        # Multi-image guard: NEVER silently drop extra images!
        if len(images) > 1 and not multi_img_ok:
            METRICS['errors_total'] += 1
            self._send_json(400, {
                'error': {
                    'message': f'Multi-image prompts ({len(images)} images) are not supported on current engine ({eid or "unknown"}); send at most 1 image.',
                    'type': 'invalid_request_error',
                }
            })
            return

        # Defensive MTP guard for legacy V4.6 engine (Engine V5 handles seamless fallback internally)
        mtp_api_disabled_reason = None
        is_v5_engine = bool(eid and 'r05-v5' in eid)
        if use_mtp and not is_v5_engine:
            est_mtp_end = (2048 if len(prompt_ids) > 4096 else len(prompt_ids)) + max_tokens + 8
            if est_mtp_end >= 16384:
                use_mtp = False
                mtp_api_disabled_reason = 'api_guard_legacy_16k_mtp_limit'

        req_id = ('chatcmpl-' if is_chat else 'cmpl-') + uuid.uuid4().hex[:16]
        created = int(time.time())
        t_enqueued = time.perf_counter()
        METRICS['requests_total'] += 1

        with STATE_LOCK:
            STATE['queue_depth'] += 1

        remote_tok_file = None
        remote_img_files = []
        entered_sem = False
        try:
            GEN_SEM.acquire()
            entered_sem = True
            queue_wait_ms = (time.perf_counter() - t_enqueued) * 1000.0
            with STATE_LOCK:
                STATE['active_in_flight'] += 1
                STATE['busy'] = True
                STATE['active_phase'] = 'vision' if images else 'prefill'
                STATE['active_req_start_ts'] = time.time()
                STATE['prefill_done'] = 0
                STATE['prefill_total'] = len(prompt_ids)
                STATE['active_generated'] = 0

            use_vision = False
            if images:
                with VISION_LOCK:
                    total_encoded_img_tokens = 0
                    for idx_im, im in enumerate(images):
                        rf = f'/dev/shm/nc422_api_img_{uuid.uuid4().hex}_{idx_im}.f32'
                        remote_img_files.append(rf)
                        spark.upload_bytes(1, rf, im.tobytes())
                        vreq = {
                            'op': 'encode_vision', 'chw_f32_path': rf,
                            'height': int(im.shape[1]), 'width': int(im.shape[2]),
                        }
                        if idx_im > 0:
                            vreq['append'] = True
                        vp = open_spark_rpc(vreq, connect_timeout=15)
                        vline = vp.stdout.readline()
                        vp.wait(timeout=90)
                        spark.run_remote(1, f'rm -f {shlex.quote(rf)}', check=False)
                        remote_img_files.remove(rf)
                        if not vline:
                            METRICS['errors_total'] += 1
                            self._send_json(503, {'error': {'message': 'vision encoder connection failed', 'type': 'server_error'}})
                            return
                        vres = json.loads(vline.decode())
                        _note_heartbeat()
                        if not vres.get('ok'):
                            METRICS['errors_total'] += 1
                            self._send_json(400, {'error': {'message': f"vision error: {vres.get('error')}", 'type': 'invalid_request_error'}})
                            return
                        total_encoded_img_tokens = int(vres.get('total_img_tokens', vres.get('n_img_tokens', 0)))
                    expected_img_toks = prompt_ids.count(TOK_IMG)
                    if total_encoded_img_tokens != expected_img_toks:
                        METRICS['errors_total'] += 1
                        self._send_json(400, {
                            'error': {
                                'message': f'vision token count mismatch: encoded={total_encoded_img_tokens} vs prompt [IMG]={expected_img_toks}',
                                'type': 'invalid_request_error',
                            }
                        })
                        return
                    use_vision = True

            with STATE_LOCK:
                STATE['active_phase'] = 'prefill'

            req_cb = int(body.get('concurrent_batch', 0) or 0)
            req_2way = bool(body.get('concurrent_2way', False))
            if req_cb <= 0:
                if req_2way:
                    req_cb = 2
                elif MAX_CONCURRENT >= 2 and not use_vision and (len(prompt_ids) + max_tokens + 8 <= 8192):
                    req_cb = MAX_CONCURRENT
                else:
                    req_cb = 1

            engine_req = {
                'op': 'generate',
                'max_tokens': max_tokens,
                'mtp': use_mtp,
                'concurrent_2way': (req_cb >= 2),
                'concurrent_batch': req_cb,
                'prefix_cache': use_prefix,
                'use_vision': use_vision,
                'temperature': temperature,
                'top_p': top_p,
                'top_k': top_k,
                'min_p': min_p,
                'repetition_penalty': rep_pen,
                'presence_penalty': pres_pen,
                'frequency_penalty': freq_pen,
                'seed': seed,
            }
            if 'mtp_depth' in body and body['mtp_depth'] is not None:
                engine_req['mtp_depth'] = max(0, min(3, int(body['mtp_depth'])))
            if body.get('moe_path') in ('auto', 'e2m1_only', 'fused_only', 'canonical_e2m1'):
                engine_req['moe_path'] = str(body['moe_path'])
            if len(prompt_ids) > 4096:
                remote_tok_file = f'/dev/shm/nc422_api_toks_{uuid.uuid4().hex}.bin'
                spark.upload_bytes(1, remote_tok_file, np.asarray(prompt_ids, dtype=np.int32).tobytes())
                engine_req['tokens_file'] = remote_tok_file
            else:
                engine_req['tokens'] = prompt_ids

            meta_ctx = {
                'queue_wait_ms': round(queue_wait_ms, 2),
                'reasoning_effort_effective': effort,
                'reasoning_effort_mapped_from': mapped_from,
                'structured_output_mode': structured_mode,
                'mtp_api_disabled_reason': mtp_api_disabled_reason,
                'images_count': len(images),
            }

            proc = open_spark_rpc(engine_req, connect_timeout=15)
            try:
                if stream:
                    self._handle_stream(proc, is_chat, req_id, created, len(prompt_ids), stops, include_usage, meta_ctx)
                else:
                    self._handle_non_stream(proc, is_chat, req_id, created, len(prompt_ids), stops, meta_ctx)
            except (BrokenPipeError, ConnectionResetError):
                METRICS['requests_cancelled'] += 1
                try:
                    proc.terminate()
                except Exception:
                    pass
            finally:
                try:
                    proc.wait(timeout=10)
                except Exception:
                    proc.kill()
                    try:
                        proc.wait(timeout=3)
                    except Exception:
                        pass
                if remote_tok_file:
                    spark.run_remote(1, f'rm -f {shlex.quote(remote_tok_file)}', check=False)
                for rf in remote_img_files:
                    spark.run_remote(1, f'rm -f {shlex.quote(rf)}', check=False)
        finally:
            if entered_sem:
                GEN_SEM.release()
            with STATE_LOCK:
                if entered_sem:
                    STATE['active_in_flight'] = max(0, STATE['active_in_flight'] - 1)
                STATE['busy'] = (STATE['active_in_flight'] > 0)
                if not STATE['busy']:
                    STATE['active_phase'] = 'idle'
                    STATE['active_req_start_ts'] = None
                STATE['queue_depth'] -= 1

    def _emit_sse(self, obj: dict):
        self.wfile.write(('data: ' + json.dumps(obj, ensure_ascii=False) + '\n\n').encode('utf-8'))
        self.wfile.flush()

    def _emit_sse_comment(self, text: str):
        self.wfile.write(f': {text}\n\n'.encode('utf-8'))
        self.wfile.flush()

    def _handle_stream(self, proc, is_chat: bool, req_id: str, created: int, prompt_len: int,
                       stops: list[str], include_usage: bool, meta_ctx: dict):
        self.send_response(200)
        self._cors_headers()
        self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('Connection', 'close')
        self.end_headers()

        if is_chat:
            self._emit_sse({
                'id': req_id, 'object': 'chat.completion.chunk', 'created': created, 'model': MODEL_ID,
                'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}],
            })

        gen_ids = []
        in_think = False
        in_tool = False
        think_ids = []
        content_ids = []
        prev_think = ''
        prev_content = ''
        finish_reason = 'stop'
        stopped_early = False
        prefill_ev = {}
        done_ev = {}
        mtp_fallback_ev = None
        engine_err = None

        for raw_line in proc.stdout:
            if not raw_line:
                continue
            ev = json.loads(raw_line.decode())
            _note_heartbeat()
            if 'error' in ev:
                engine_err = ev['error']
                METRICS['errors_total'] += 1
                self._emit_sse({'error': {'message': str(engine_err), 'type': 'server_error'}})
                self.wfile.write(b'data: [DONE]\n\n')
                self.wfile.flush()
                return
            et = ev.get('event')
            if et == 'prefill_progress':
                with STATE_LOCK:
                    STATE['prefill_done'] = int(ev.get('done', 0))
                    STATE['prefill_total'] = int(ev.get('total', prompt_len))
                # Write SSE comment so client disconnect during long prefill triggers BrokenPipeError immediately!
                self._emit_sse_comment(f"prefill {ev.get('done', 0)}/{ev.get('total', prompt_len)}")
            elif et == 'prefill_done':
                prefill_ev = ev
                METRICS['last_ttft_ms'] = ev.get('ttft_ms', 0.0)
                with STATE_LOCK:
                    STATE['active_phase'] = 'decode'
                    STATE['prefill_done'] = prompt_len
            elif et == 'mtp_fallback':
                mtp_fallback_ev = ev
                METRICS['mtp_fallbacks_total'] += 1
            elif et == 'token':
                tid = ev['id']
                with STATE_LOCK:
                    STATE['active_generated'] += 1
                if tid == TOK_EOS:
                    continue
                gen_ids.append(tid)

                if not is_chat:
                    cur = TOK.decode(gen_ids, keep_special=False).rstrip('\ufffd')
                    hit, cut = check_stop_strings(cur, stops)
                    emit_lim = len(cut) if hit else safe_stream_prefix_len(cut, stops)
                    if emit_lim > len(prev_content):
                        delta = cut[len(prev_content):emit_lim]
                        prev_content = cut[:emit_lim]
                        self._emit_sse({
                            'id': req_id, 'object': 'text_completion', 'created': created, 'model': MODEL_ID,
                            'choices': [{'index': 0, 'text': delta, 'finish_reason': None}],
                        })
                    if hit:
                        stopped_early = True
                        proc.terminate()
                        break
                    continue

                if tid == TOK_THINK_OPEN and len(gen_ids) == 1:
                    in_think = True
                    continue
                if tid == TOK_THINK_CLOSE and in_think:
                    in_think = False
                    continue
                if tid == TOK_TOOL_CALLS:
                    in_think = False
                    in_tool = True
                    continue
                if in_tool:
                    continue
                if in_think:
                    think_ids.append(tid)
                    cur = TOK.decode(think_ids, keep_special=False).rstrip('\ufffd')
                    if len(cur) > len(prev_think):
                        delta = cur[len(prev_think):]
                        prev_think = cur
                        self._emit_sse({
                            'id': req_id, 'object': 'chat.completion.chunk', 'created': created, 'model': MODEL_ID,
                            'choices': [{'index': 0, 'delta': {'reasoning_content': delta}, 'finish_reason': None}],
                        })
                else:
                    content_ids.append(tid)
                    cur = TOK.decode(content_ids, keep_special=False).rstrip('\ufffd')
                    hit, cut = check_stop_strings(cur, stops)
                    emit_lim = len(cut) if hit else safe_stream_prefix_len(cut, stops)
                    if emit_lim > len(prev_content):
                        delta = cut[len(prev_content):emit_lim]
                        prev_content = cut[:emit_lim]
                        self._emit_sse({
                            'id': req_id, 'object': 'chat.completion.chunk', 'created': created, 'model': MODEL_ID,
                            'choices': [{'index': 0, 'delta': {'content': delta}, 'finish_reason': None}],
                        })
                    if hit:
                        stopped_early = True
                        proc.terminate()
                        break
            elif et == 'done':
                done_ev = ev
                finish_reason = ev.get('finish_reason', 'stop')

        # Flush any trailing buffered text held back for stop-string prefix matching
        if not stopped_early and not in_tool:
            cur_final = TOK.decode(gen_ids if not is_chat else content_ids, keep_special=False).rstrip('\ufffd')
            hit, cut = check_stop_strings(cur_final, stops)
            if len(cut) > len(prev_content):
                delta = cut[len(prev_content):]
                prev_content = cut
                if is_chat:
                    self._emit_sse({
                        'id': req_id, 'object': 'chat.completion.chunk', 'created': created, 'model': MODEL_ID,
                        'choices': [{'index': 0, 'delta': {'content': delta}, 'finish_reason': None}],
                    })
                else:
                    self._emit_sse({
                        'id': req_id, 'object': 'text_completion', 'created': created, 'model': MODEL_ID,
                        'choices': [{'index': 0, 'text': delta, 'finish_reason': None}],
                    })
            if hit:
                stopped_early = True

        if is_chat and in_tool:
            _, _, tcs, _, _ = parse_v15_output(TOK, gen_ids)
            if tcs:
                finish_reason = 'tool_calls'
                for idx, tc in enumerate(tcs):
                    self._emit_sse({
                        'id': req_id, 'object': 'chat.completion.chunk', 'created': created, 'model': MODEL_ID,
                        'choices': [{'index': 0, 'delta': {
                            'tool_calls': [{
                                'index': idx, 'id': tc['id'], 'type': 'function',
                                'function': {'name': tc['function']['name'], 'arguments': tc['function']['arguments']},
                            }],
                        }, 'finish_reason': None}],
                    })

        if stopped_early:
            finish_reason = 'stop'
        elif not done_ev and not gen_ids:
            METRICS['errors_total'] += 1
            self._emit_sse({'error': {'message': 'engine stream terminated before response', 'type': 'server_error'}})
            self.wfile.write(b'data: [DONE]\n\n')
            self.wfile.flush()
            return

        gen_cnt = done_ev.get('generated', len(gen_ids))
        METRICS['tokens_generated'] += gen_cnt
        if done_ev.get('decode_tok_s'):
            METRICS['last_decode_tok_s'] = done_ev['decode_tok_s']

        end_chunk = {
            'id': req_id,
            'object': 'chat.completion.chunk' if is_chat else 'text_completion',
            'created': created, 'model': MODEL_ID,
            'choices': [{'index': 0, 'delta': {} if is_chat else None, 'finish_reason': finish_reason}],
        }
        if not is_chat:
            end_chunk['choices'][0] = {'index': 0, 'text': '', 'finish_reason': finish_reason}
        if include_usage:
            end_chunk['usage'] = {
                'prompt_tokens': prompt_len,
                'completion_tokens': gen_cnt,
                'total_tokens': prompt_len + gen_cnt,
                'thinking_tokens': len(think_ids) if is_chat else 0,
                'formal_tokens': len(content_ids) if is_chat else len(gen_ids),
            }
        m_obj = {
            'ttft_ms': round(prefill_ev['ttft_ms'], 2) if 'ttft_ms' in prefill_ev else None,
            'decode_tok_s': round(done_ev['decode_tok_s'], 3) if 'decode_tok_s' in done_ev else None,
            'mtp_effective': done_ev.get('mtp', prefill_ev.get('mtp')),
            'mtp_depth': done_ev.get('mtp_depth'),
            'mtp_fallback': bool(done_ev.get('mtp_fallback', mtp_fallback_ev is not None)),
            'mtp_avg_accept': round(done_ev['mtp_avg_accept'], 2) if 'mtp_avg_accept' in done_ev else None,
            'concurrent_2way': done_ev.get('concurrent_2way'),
            'slot_id': done_ev.get('slot_id'),
            'max_batch_seen': done_ev.get('max_batch_seen'),
            'paired_2way_steps': done_ev.get('paired_2way_steps'),
            'solo_steps': done_ev.get('solo_steps'),
            'prefix_reused': prefill_ev.get('prefix_reused'),
            'cache_slots': done_ev.get('cache_slots'),
            'kv_pages': done_ev.get('kv_pages'),
            'kv_mode': done_ev.get('kv_mode'),
            'ssd_delta_B': done_ev.get('ssd_delta_B'),  # None if early-stopped (never fake 0!)
            'swap_B': done_ev.get('swap_B'),            # None if early-stopped (never fake 0!)
            **meta_ctx,
        }
        end_chunk['r05_metrics'] = m_obj
        end_chunk['r04_metrics'] = m_obj
        self._emit_sse(end_chunk)
        self.wfile.write(b'data: [DONE]\n\n')
        self.wfile.flush()

    def _handle_non_stream(self, proc, is_chat: bool, req_id: str, created: int, prompt_len: int,
                           stops: list[str], meta_ctx: dict):
        gen_ids = []
        prefill = {}
        done = {}
        mtp_fallback_ev = None
        t_first_tok = None
        for raw_line in proc.stdout:
            if not raw_line:
                continue
            ev = json.loads(raw_line.decode())
            _note_heartbeat()
            if 'error' in ev:
                METRICS['errors_total'] += 1
                self._send_json(500, {'error': {'message': str(ev['error']), 'type': 'server_error'}})
                return
            et = ev.get('event')
            if et == 'prefill_progress':
                with STATE_LOCK:
                    STATE['prefill_done'] = int(ev.get('done', 0))
                    STATE['prefill_total'] = int(ev.get('total', prompt_len))
            elif et == 'prefill_done':
                prefill = ev
                METRICS['last_ttft_ms'] = ev.get('ttft_ms', 0.0)
                with STATE_LOCK:
                    STATE['active_phase'] = 'decode'
                    STATE['prefill_done'] = prompt_len
            elif et == 'mtp_fallback':
                mtp_fallback_ev = ev
                METRICS['mtp_fallbacks_total'] += 1
            elif et == 'token':
                if t_first_tok is None:
                    t_first_tok = time.time()
                with STATE_LOCK:
                    STATE['active_generated'] += 1
                if ev['id'] != TOK_EOS:
                    gen_ids.append(ev['id'])
                    if stops:
                        if is_chat:
                            _, c_txt, _, _, _ = parse_v15_output(TOK, gen_ids)
                            hit, _ = check_stop_strings(c_txt, stops)
                        else:
                            hit, _ = check_stop_strings(TOK.decode(gen_ids, keep_special=False), stops)
                        if hit:
                            proc.terminate()
                            break
            elif et == 'done':
                done = ev

        if not done and not prefill:
            METRICS['errors_total'] += 1
            self._send_json(503, {'error': {'message': 'engine disconnected before producing output', 'type': 'server_error'}})
            return

        gen_cnt = done.get('generated', len(gen_ids))
        METRICS['tokens_generated'] += gen_cnt
        dec_tps = done.get('decode_tok_s')
        if dec_tps is None and t_first_tok and len(gen_ids) > 1:
            dt = max(1e-4, time.time() - t_first_tok)
            dec_tps = (len(gen_ids) - 1) / dt
        if dec_tps:
            METRICS['last_decode_tok_s'] = dec_tps

        m_obj = {
            'ttft_ms': round(prefill['ttft_ms'], 2) if 'ttft_ms' in prefill else None,
            'decode_tok_s': round(dec_tps, 3) if dec_tps is not None else None,
            'mtp_effective': done.get('mtp', prefill.get('mtp')),
            'mtp_fallback': bool(done.get('mtp_fallback', mtp_fallback_ev is not None)),
            'mtp_avg_accept': round(done['mtp_avg_accept'], 2) if 'mtp_avg_accept' in done else None,
            'concurrent_2way': done.get('concurrent_2way'),
            'slot_id': done.get('slot_id'),
            'max_batch_seen': done.get('max_batch_seen'),
            'mtp_depth': done.get('mtp_depth'),
            'paired_2way_steps': done.get('paired_2way_steps'),
            'solo_steps': done.get('solo_steps'),
            'prefix_reused': prefill.get('prefix_reused'),
            'cache_slots': done.get('cache_slots'),
            'kv_pages': done.get('kv_pages'),
            'kv_mode': done.get('kv_mode'),
            'ssd_delta_B': done.get('ssd_delta_B'),  # None if early-stopped (never fake 0!)
            'swap_B': done.get('swap_B'),            # None if early-stopped (never fake 0!)
            **meta_ctx,
        }

        if not is_chat:
            txt = TOK.decode(gen_ids, keep_special=False)
            hit, txt = check_stop_strings(txt, stops)
            resp = {
                'id': req_id, 'object': 'text_completion', 'created': created, 'model': MODEL_ID,
                'choices': [{'index': 0, 'text': txt, 'finish_reason': 'stop' if hit else done.get('finish_reason', 'stop')}],
                'usage': {'prompt_tokens': prompt_len, 'completion_tokens': gen_cnt, 'total_tokens': prompt_len + gen_cnt},
                'r05_metrics': m_obj,
                'r04_metrics': m_obj,
            }
            self._send_json(200, resp)
            return

        reasoning, content, tool_calls, think_cnt, formal_cnt = parse_v15_output(TOK, gen_ids)
        hit, content = check_stop_strings(content, stops)
        finish_reason = 'tool_calls' if tool_calls else ('stop' if hit else done.get('finish_reason', 'stop'))
        msg_obj = {'role': 'assistant', 'content': content if content else (None if tool_calls else '')}
        if reasoning:
            msg_obj['reasoning_content'] = reasoning
        if tool_calls:
            msg_obj['tool_calls'] = tool_calls

        resp = {
            'id': req_id, 'object': 'chat.completion', 'created': created, 'model': MODEL_ID,
            'choices': [{'index': 0, 'message': msg_obj, 'finish_reason': finish_reason}],
            'usage': {
                'prompt_tokens': prompt_len, 'completion_tokens': gen_cnt, 'total_tokens': prompt_len + gen_cnt,
                'thinking_tokens': think_cnt, 'formal_tokens': formal_cnt,
            },
            'r05_metrics': m_obj,
            'r04_metrics': m_obj,
        }
        self._send_json(200, resp)


def main():
    global TOK
    sys.stderr.write(f'[api] Loading V15 Tekken multimodal+tool tokenizer ({API_VERSION})...\n')
    TOK = V15TokenizerFull()
    st0, _ = query_engine_status_fast(timeout_s=5.0)
    if st0:
        _note_heartbeat(st0)
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    sys.stderr.write(f'[api] R05 research API on http://{HOST}:{PORT}\n')
    sys.stderr.flush()
    srv.serve_forever()


if __name__ == '__main__':
    main()
