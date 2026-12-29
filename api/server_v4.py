#!/usr/bin/env python3
"""Experimental OpenAI-compatible adapter. See docs/limitations.md."""
import base64, hashlib, io, json, os, re, shlex, subprocess, sys, threading, time, urllib.request, uuid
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
TEK_SHA = '27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c'
TEK_LOCAL = Path(str(Path(__file__).resolve().parents[1] / 'meta/tekken.json'))
HOST = os.environ.get('NC422_API_HOST', '127.0.0.1')
PORT = int(os.environ.get('NC422_API_PORT', '8422'))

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
    raise ValueError("Use a base64 image data URI")


class V15TokenizerFull:
    def __init__(self):
        raw = TEK_LOCAL.read_bytes()
        if hashlib.sha256(raw).hexdigest() != TEK_SHA:
            raise RuntimeError('tekken.json SHA-256 mismatch')
        tek = json.loads(raw)
        c = tek['config']
        v = TokenizerVersion(c['version'])
        settings = tek['model_settings_builder']['reasoning_effort']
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

    def _patch_effort(self, ids: list[int], effort: str) -> list[int]:
        if effort != 'high' and TOK_SETTINGS_OPEN in ids and TOK_SETTINGS_CLOSE in ids:
            a, b = ids.index(TOK_SETTINGS_OPEN), ids.index(TOK_SETTINGS_CLOSE)
            enc = lambda m: self.tok.encode(json.dumps({'reasoning_effort': m}, sort_keys=True), bos=False, eos=False)
            if ids[a + 1:b] == enc('high'):
                ids = ids[:a + 1] + enc(effort) + ids[b:]
        return ids

    def encode_chat_openai(self, body: dict):
        """Convert full OpenAI chat completion request (messages, tools, tool_choice, response_format, images) -> (token_ids, images)."""
        raw_msgs = body['messages']
        effort = str(body.get('reasoning_effort', 'high')).lower()
        if effort not in ('low', 'high', 'max'):
            raise ValueError('Expected low, high or max')

        # Response format instruction (json_object / json_schema)
        resp_fmt = body.get('response_format')
        json_sys_hint = None
        if isinstance(resp_fmt, dict):
            rtype = resp_fmt.get('type')
            if rtype == 'json_object':
                json_sys_hint = 'You MUST output ONLY a single valid JSON object with no markdown fences and no surrounding prose.'
            elif rtype == 'json_schema':
                js = resp_fmt.get('json_schema', {})
                schema = js.get('schema', js)
                json_sys_hint = (
                    'You MUST output ONLY a single valid JSON value strictly conforming to this JSON Schema '
                    '(no markdown fences, no commentary):\n' + json.dumps(schema, ensure_ascii=False)
                )

        # Tool choice hint if required or specific function forced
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
                        # Mistral V15 validator accepts arbitrary or 9-char ids; normalize cleanly
                        mc_tcs.append(ToolCall(id=cid, function=FunctionCall(name=fn['name'], arguments=args)))
                mc_msgs.append(AssistantMessage(content=content if content else None, tool_calls=mc_tcs))
            elif role == 'tool':
                txt = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
                mc_msgs.append(ToolMessage(
                    name=m.get('name', 'tool'),
                    tool_call_id=str(m.get('tool_call_id', 'call00001')),
                    content=txt,
                ))

        if json_sys_hint and not injected_hint:
            mc_msgs.insert(0, SystemMessage(content=json_sys_hint))

        req = ChatCompletionRequest(messages=mc_msgs, tools=mc_tools, reasoning_effort='high')
        enc = self.api.encode_chat_completion(req)
        ids = self._patch_effort(list(enc.tokens), effort)
        images = [np.ascontiguousarray(im, dtype=np.float32) for im in (enc.images or [])]
        if len(images) > 1:
            raise ValueError("Only one image is supported per prompt")
        return ids, images

    def encode_raw(self, prompt: str) -> list[int]:
        return list(self.tok.encode(prompt, bos=True, eos=False))

    def decode(self, ids: list[int], keep_special: bool = False) -> str:
        policy = SpecialTokenPolicy.KEEP if keep_special else SpecialTokenPolicy.IGNORE
        return self.api.decode(ids, special_token_policy=policy)


def parse_v15_output(tok: V15TokenizerFull, gen_ids: list[int]):
    """Parse raw V15 generated token IDs into (reasoning_content, content, tool_calls)."""
    reasoning_ids = []
    content_ids = []
    tool_calls = []

    i = 0
    n = len(gen_ids)
    # 1. Optional [THINK] ... [/THINK] prefix
    if i < n and gen_ids[i] == TOK_THINK_OPEN:
        i += 1
        while i < n and gen_ids[i] != TOK_THINK_CLOSE:
            reasoning_ids.append(gen_ids[i])
            i += 1
        if i < n and gen_ids[i] == TOK_THINK_CLOSE:
            i += 1

    # 2. Remaining tokens: text content and/or one or more [TOOL_CALLS]name[ARGS]{...}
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
    return reasoning, content, tool_calls


def open_spark_rpc(req_obj: dict):
    payload = (json.dumps(req_obj, separators=(',', ':')) + '\n').encode()
    py_bridge = (
        "import socket, sys\n"
        "s = socket.create_connection(('127.0.0.1', 18422), timeout=30)\n"
        "s.settimeout(None)\n"
        "s.sendall(sys.stdin.buffer.read())\n"
        "f = s.makefile('rb')\n"
        "for line in f:\n"
        "    sys.stdout.buffer.write(line)\n"
        "    sys.stdout.buffer.flush()\n"
        "s.close()\n"
    )
    proc = subprocess.Popen(
        spark.ssh_cmd(1) + ['python3 -u -c ' + shlex.quote(py_bridge)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    proc.stdin.write(payload)
    proc.stdin.close()
    return proc


def check_stop_strings(text: str, stops: list[str]):
    for s in stops:
        idx = text.find(s)
        if idx != -1:
            return True, text[:idx]
    return False, text


TOK = None
GEN_LOCK = threading.Lock()
QUEUE_DEPTH = 0
QUEUE_LOCK = threading.Lock()
METRICS = {
    'requests_total': 0,
    'requests_cancelled': 0,
    'tokens_generated': 0,
    'last_decode_tok_s': 0.0,
    'last_ttft_ms': 0.0,
}


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *args):
        # Privacy: NEVER log prompts, tool args, or outputs — only method/path/status!
        sys.stderr.write(f"[api] {self.command} {self.path} -> {args[1] if len(args) > 1 else ''}\n")
        sys.stderr.flush()

    def _cors_headers(self):
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Authorization, Content-Type')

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
            try:
                proc = open_spark_rpc({'op': 'status'})
                line = proc.stdout.readline()
                proc.wait(timeout=15)
                st = json.loads(line.decode())
                with QUEUE_LOCK:
                    qd = QUEUE_DEPTH
                self._send_json(200, {'status': 'ok', 'model': MODEL_ID, 'queue_depth': qd, **st})
            except Exception as e:
                self._send_json(503, {'status': 'error', 'error': type(e).__name__})
        elif path == '/v1/models':
            self._send_json(200, {
                'object': 'list',
                'data': [{
                    'id': MODEL_ID, 'object': 'model', 'created': 1734700000,
                    'owned_by': 'local-r04-dual-spark',
                    'max_model_len': 262144,
                    'capabilities': {
                        'reasoning': True, 'tool_calling': True, 'vision': True,
                        'json_schema': True, 'streaming': True, 'prefix_caching': True, 'mtp': True,
                    },
                }],
            })
        elif path == '/metrics':
            lines = [
                f"nc422_requests_total {METRICS['requests_total']}",
                f"nc422_requests_cancelled {METRICS['requests_cancelled']}",
                f"nc422_tokens_generated {METRICS['tokens_generated']}",
                f"nc422_last_decode_tok_s {METRICS['last_decode_tok_s']:.3f}",
                f"nc422_last_ttft_ms {METRICS['last_ttft_ms']:.1f}",
                f"nc422_queue_depth {QUEUE_DEPTH}",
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
            body = json.loads(self.rfile.read(length).decode('utf-8'))
            max_tokens = int(body.get('max_completion_tokens', body.get('max_tokens', 1024)))
            if not 1 <= max_tokens <= 8192:
                raise ValueError("Choose max_tokens between 1 and 8192")
            stream = bool(body.get('stream', False))
            include_usage = bool((body.get('stream_options') or {}).get('include_usage', True))
            temperature = float(body.get('temperature', 0.0))
            top_p = float(body.get('top_p', 1.0))
            top_k = int(body.get('top_k', 0))
            min_p = float(body.get('min_p', 0.0))
            rep_pen = float(body.get('repetition_penalty', 1.0))
            pres_pen = float(body.get('presence_penalty', 0.0))
            freq_pen = float(body.get('frequency_penalty', 0.0))
            seed = int(body.get('seed', int(time.time() * 1000) & 0x7fffffff))
            use_mtp = bool(body.get('mtp', True))
            use_prefix = bool(body.get('prefix_cache', True))
            raw_stop = body.get('stop')
            stops = [raw_stop] if isinstance(raw_stop, str) and raw_stop else (
                [s for s in raw_stop if isinstance(s, str) and s] if isinstance(raw_stop, list) else []
            )

            images = []
            if is_chat:
                prompt_ids, images = TOK.encode_chat_openai(body)
            else:
                prompt_val = body.get('prompt', '')
                if isinstance(prompt_val, list):
                    prompt_val = prompt_val[0] if prompt_val else ''
                prompt_ids = TOK.encode_raw(str(prompt_val))
        except Exception as e:
            self._send_json(400, {'error': {'message': f'bad request: {type(e).__name__}: {e}', 'type': 'invalid_request_error'}})
            return

        req_id = ('chatcmpl-' if is_chat else 'cmpl-') + uuid.uuid4().hex[:16]
        created = int(time.time())
        METRICS['requests_total'] += 1

        with QUEUE_LOCK:
            global QUEUE_DEPTH
            QUEUE_DEPTH += 1

        remote_tok_file = None
        remote_img_file = None
        try:
            with GEN_LOCK:
                use_vision = False
                if images:
                    # Encode first image natively on Spark 1 GPU via Zero-SSD-Read Pixtral ViT!
                    im0 = images[0]
                    remote_img_file = f'/dev/shm/nc422_api_img_{uuid.uuid4().hex[:8]}.f32'
                    spark.upload_bytes(1, remote_img_file, im0.tobytes())
                    vp = open_spark_rpc({
                        'op': 'encode_vision', 'chw_f32_path': remote_img_file,
                        'height': int(im0.shape[1]), 'width': int(im0.shape[2]),
                    })
                    vline = vp.stdout.readline()
                    vp.wait(timeout=60)
                    spark.run_remote(1, f'rm -f {shlex.quote(remote_img_file)}', check=False)
                    remote_img_file = None
                    vres = json.loads(vline.decode())
                    if not vres.get('ok'):
                        self._send_json(400, {'error': {'message': f"vision error: {vres.get('error')}", 'type': 'invalid_request_error'}})
                        return
                    use_vision = True

                engine_req = {
                    'op': 'generate',
                    'max_tokens': max_tokens,
                    'mtp': use_mtp,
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
                if len(prompt_ids) > 4096:
                    # Binary upload for 8K..512K+ ultra-long prompts (fast, tiny!)
                    remote_tok_file = f'/dev/shm/nc422_api_toks_{uuid.uuid4().hex[:8]}.bin'
                    spark.upload_bytes(1, remote_tok_file, np.asarray(prompt_ids, dtype=np.int32).tobytes())
                    engine_req['tokens_file'] = remote_tok_file
                else:
                    engine_req['tokens'] = prompt_ids

                proc = open_spark_rpc(engine_req)
                try:
                    if stream:
                        self._handle_stream(proc, is_chat, req_id, created, len(prompt_ids), stops, include_usage)
                    else:
                        self._handle_non_stream(proc, is_chat, req_id, created, len(prompt_ids), stops)
                except (BrokenPipeError, ConnectionResetError):
                    METRICS['requests_cancelled'] += 1
                    proc.terminate()
                finally:
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        proc.kill()
                    if remote_tok_file:
                        spark.run_remote(1, f'rm -f {shlex.quote(remote_tok_file)}', check=False)
                    if remote_img_file:
                        spark.run_remote(1, f'rm -f {shlex.quote(remote_img_file)}', check=False)
        finally:
            with QUEUE_LOCK:
                QUEUE_DEPTH -= 1

    def _emit_sse(self, obj: dict):
        self.wfile.write(('data: ' + json.dumps(obj, ensure_ascii=False) + '\n\n').encode('utf-8'))
        self.wfile.flush()

    def _handle_stream(self, proc, is_chat: bool, req_id: str, created: int, prompt_len: int, stops: list[str], include_usage: bool):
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
        done_ev = {}

        for raw_line in proc.stdout:
            ev = json.loads(raw_line.decode())
            et = ev.get('event')
            if et == 'prefill_done':
                METRICS['last_ttft_ms'] = ev.get('ttft_ms', 0.0)
            elif et == 'token':
                tid = ev['id']
                if tid == TOK_EOS:
                    continue
                gen_ids.append(tid)

                if not is_chat:
                    cur = TOK.decode(gen_ids, keep_special=False).rstrip('\ufffd')
                    hit, cut = check_stop_strings(cur, stops)
                    if len(cut) > len(prev_content):
                        delta = cut[len(prev_content):]
                        prev_content = cut
                        self._emit_sse({
                            'id': req_id, 'object': 'text_completion', 'created': created, 'model': MODEL_ID,
                            'choices': [{'index': 0, 'text': delta, 'finish_reason': None}],
                        })
                    if hit:
                        stopped_early = True
                        proc.terminate()
                        break
                    continue

                # Chat mode: clean state machine splitting [THINK], content, and [TOOL_CALLS]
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
                    # Buffer tool call tokens cleanly and emit structured OpenAI delta.tool_calls at completion!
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
                    if len(cut) > len(prev_content):
                        delta = cut[len(prev_content):]
                        prev_content = cut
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

        # If any V15 tool calls were generated, emit clean OpenAI streaming tool_calls deltas!
        if is_chat and in_tool:
            _, _, tcs = parse_v15_output(TOK, gen_ids)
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
            }
        if done_ev:
            end_chunk['r04_metrics'] = {
                'decode_tok_s': round(done_ev.get('decode_tok_s', 0.0), 3),
                'mtp_avg_accept': round(done_ev.get('mtp_avg_accept', 1.0), 2),
                'prefix_reused': done_ev.get('prefix_reused', 0),
                'ssd_delta_B': done_ev.get('ssd_delta_B', 0),
                'swap_B': done_ev.get('swap_B', 0),
            }
        self._emit_sse(end_chunk)
        self.wfile.write(b'data: [DONE]\n\n')
        self.wfile.flush()

    def _handle_non_stream(self, proc, is_chat: bool, req_id: str, created: int, prompt_len: int, stops: list[str]):
        gen_ids = []
        prefill = {}
        done = {}
        t_first_tok = None
        for raw_line in proc.stdout:
            ev = json.loads(raw_line.decode())
            et = ev.get('event')
            if et == 'prefill_done':
                prefill = ev
                METRICS['last_ttft_ms'] = ev.get('ttft_ms', 0.0)
            elif et == 'token':
                if t_first_tok is None:
                    t_first_tok = time.time()
                if ev['id'] != TOK_EOS:
                    gen_ids.append(ev['id'])
                    if stops:
                        txt = TOK.decode(gen_ids, keep_special=False)
                        hit, _ = check_stop_strings(txt, stops)
                        if hit:
                            proc.terminate()
                            break
            elif et == 'done':
                done = ev

        gen_cnt = done.get('generated', len(gen_ids))
        METRICS['tokens_generated'] += gen_cnt
        dec_tps = done.get('decode_tok_s', 0.0)
        if not dec_tps and t_first_tok and len(gen_ids) > 1:
            dt = max(1e-4, time.time() - t_first_tok)
            dec_tps = (len(gen_ids) - 1) / dt
        if dec_tps:
            METRICS['last_decode_tok_s'] = dec_tps

        r04_m = {
            'ttft_ms': round(prefill.get('ttft_ms', 0.0), 1),
            'decode_tok_s': round(dec_tps, 3),
            'mtp_avg_accept': round(done.get('mtp_avg_accept', 1.0), 2),
            'prefix_reused': prefill.get('prefix_reused', 0),
            'cache_slots': done.get('cache_slots', []),
            'kv_pages': done.get('kv_pages', []),
            'ssd_delta_B': done.get('ssd_delta_B', 0),
            'swap_B': done.get('swap_B', 0),
        }

        if not is_chat:
            txt = TOK.decode(gen_ids, keep_special=False)
            hit, txt = check_stop_strings(txt, stops)
            resp = {
                'id': req_id, 'object': 'text_completion', 'created': created, 'model': MODEL_ID,
                'choices': [{'index': 0, 'text': txt, 'finish_reason': 'stop' if hit else done.get('finish_reason', 'stop')}],
                'usage': {'prompt_tokens': prompt_len, 'completion_tokens': gen_cnt, 'total_tokens': prompt_len + gen_cnt},
                'r04_metrics': r04_m,
            }
            self._send_json(200, resp)
            return

        reasoning, content, tool_calls = parse_v15_output(TOK, gen_ids)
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
            'usage': {'prompt_tokens': prompt_len, 'completion_tokens': gen_cnt, 'total_tokens': prompt_len + gen_cnt},
            'r04_metrics': r04_m,
        }
        self._send_json(200, resp)


def main():
    global TOK
    sys.stderr.write('[api] Loading V15 Tekken multimodal+tool tokenizer...\n')
    TOK = V15TokenizerFull()
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    sys.stderr.write(f'[api] R04 V4 research API listening on http://{HOST}:{PORT}\n')
    sys.stderr.flush()
    srv.serve_forever()


if __name__ == '__main__':
    main()
