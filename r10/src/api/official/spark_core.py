"""The official front end of vLLM 16916ca8 with our engine behind it.

Everything a client sees is the official code: checking of requests, chat encoding, image processing, parsing of thinking and tool calls, stop strings, text, n answers, streaming, errors, all
endpoints. Only the engine core (scheduler + GPU workers) is replaced: SparkCore takes the same EngineCoreRequest and gives back the same EngineCoreOutputs. Where an answer ends is decided by the
official function (check_stop). What our engine cannot do is refused with HTTP 400 (refuse()), never ignored."""
import asyncio, functools, hashlib, json, os, secrets, sys, tempfile, threading, time
from types import SimpleNamespace

import numpy as np
import torch
from vllm.exceptions import VLLMValidationError
from vllm.outputs import RequestError
from vllm.v1.core.sched.utils import check_stop
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.engine.core_client import EngineCoreClient
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.metrics.stats import PrefillStats
from vllm.v1.outputs import LogprobsLists
from vllm.v1.request import RequestStatus
from vllm.v1.structured_output.backend_guidance import serialize_guidance_grammar
from vllm.v1.structured_output.request import get_structured_output_key

from link import Link

PX_RAM, TAKE = int(os.environ.get('NC422_PX_MB', '512')) << 20, threading.Lock()
IMG_BYTES = int(os.environ.get('NC422_IMG_MB', '128')) << 20      # the engine itself takes 160 MiB at most
EOS, SEQ = 2, 1 << 20      # the engine keeps 8 places free at the end of a sequence
FINISH = {RequestStatus.FINISHED_STOPPED: FinishReason.STOP, RequestStatus.FINISHED_LENGTH_CAPPED: FinishReason.LENGTH, RequestStatus.FINISHED_REPETITION: FinishReason.REPETITION}


def refuse(p):
    """What the official server can do and our engine cannot -> 400"""
    def no(field, why='is not supported by this engine'):
        raise VLLMValidationError(f'{field} {why}', parameter=field, value=None)
    if p.prompt_logprobs is not None or p.prompt_logprob_token_ids:
        no('prompt_logprobs')
    if getattr(p, 'watermarking', None):
        no('watermarking')
    if p.trace_decode_token_ids:
        no('trace_decode_token_ids')
    if p.extra_args:
        no('vllm_xargs / kv_transfer_params / ec_transfer_params')
    if p.logprobs is not None and not 0 <= p.logprobs <= 100:
        no('logprobs', 'must be between 0 and 100 on this engine')


class SparkCore(EngineCoreClient):
    def __init__(self, vllm_config, renderer=None, **_):
        self.cfg, self.link, self.max_len = vllm_config, Link(), vllm_config.model_config.max_model_len
        self.resources = SimpleNamespace(engine_dead=False, stop_requested=False)
        self.engine_ranks_managed, self.queue, self.tasks, self.state = [0], None, {}, {}
        self.img_turn, self.img_room, self.img_used = asyncio.Lock(), asyncio.Event(), 0
        self.watch, self.max_batch, self.vocab = None, int(os.environ.get('NC422_MAX_CONCURRENT', '32')), vllm_config.model_config.get_vocab_size()

    # ---- life
    def _begin(self):
        if self.queue is None:
            self.queue = asyncio.Queue()
            self.link.start()
            self.watch = asyncio.get_running_loop().create_task(self._look())

    async def _look(self):
        while True:
            try:
                self.state = await self.link.status()
            except Exception as e:
                self.state = {'ready': False, 'error': type(e).__name__}
            await asyncio.sleep(5 if self.state.get('ready') else 2)

    @property
    def ready(self):
        return bool(self.state.get('ready'))

    @property
    def engine_status(self):
        return {'id': 0, 'status': 'healthy' if self.ready else 'dead'}

    def shutdown(self, timeout=None):
        self.resources.stop_requested = True
        for t in list(self.tasks.values()) + [self.watch]:
            if t is not None:
                t.cancel()
        self.link.stop()

    def dp_engines_running(self):
        return True

    def get_engine_ranks(self):
        return [0]

    def get_kv_cache_group_metadata(self):
        return []

    async def get_supported_tasks_async(self):
        self._begin()
        return ('generate',)

    async def check_health_generate_async(self, rank):
        if not self.ready:
            raise EngineDeadError()

    async def is_sleeping_async(self):
        return False

    async def is_scheduler_paused_async(self):
        return False

    async def get_weight_version_async(self):
        return None

    async def reset_mm_cache_async(self):
        pass

    async def reset_encoder_cache_async(self):
        pass

    # ---- requests
    async def get_output_async(self):
        self._begin()
        o = await self.queue.get()
        if isinstance(o, Exception):
            raise o
        return o

    async def add_request_async(self, request):
        self._begin()
        if request.pooling_params is not None or request.prompt_embeds is not None or request.lora_request is not None:
            return self._fail(request.request_id, 'only text generation from token ids is supported', 'validation_error')
        if request.abort_immediately:
            return self.queue.put_nowait(EngineCoreOutputs(outputs=[EngineCoreOutput(request_id=request.request_id, new_token_ids=[], finish_reason=FinishReason.ABORT)]))
        t = self.tasks[request.request_id] = asyncio.get_running_loop().create_task(self._run(request))
        t.add_done_callback(lambda _: self.tasks.pop(request.request_id, None))

    async def abort_requests_async(self, request_ids):
        for i in request_ids:
            if t := self.tasks.pop(i, None):
                t.cancel()

    def _fail(self, rid, message, code='engine_error'):
        self.queue.put_nowait(EngineCoreOutputs(outputs=[EngineCoreOutput(request_id=rid, new_token_ids=[], finish_reason=FinishReason.ERROR, error=RequestError(code=code, message=message))]))

    async def _fields(self, r, files):
        """EngineCoreRequest -> request of our engine"""
        p, ids = r.sampling_params, r.prompt_token_ids
        ids = ids.tolist() if isinstance(ids, np.ndarray) else list(ids)
        q = dict(op='generate', max_tokens=max(1, min(p.max_tokens or SEQ, SEQ - 8 - len(ids))), mtp=True, concurrent_2way=True, concurrent_batch=self.max_batch, prefix_cache=False, use_vision=False,
                 temperature=p.temperature, top_p=p.top_p, top_k=max(0, p.top_k), min_p=p.min_p, repetition_penalty=p.repetition_penalty, presence_penalty=p.presence_penalty, frequency_penalty=p.frequency_penalty,
                 seed=secrets.randbits(53) if p.seed is None else p.seed & (1 << 64) - 1, ignore_eos=p.ignore_eos)
        if r.cache_salt:
            q['keep'] = False                                       # nothing of this conversation is shared with or kept for others
        if p.stop_token_ids:
            q['stop_ids'] = sorted(p.stop_token_ids_set)
        if p.min_tokens:
            q['min_tokens'] = p.min_tokens
        if p.thinking_token_budget is not None:
            q['think_budget'] = min(p.thinking_token_budget, 2**31 - 1)
        if p.logprobs is not None or p.logprob_token_ids:
            q['logprobs'] = len(p.logprob_token_ids) if p.logprob_token_ids else p.logprobs
            if p.logprob_token_ids:
                q['lp_ids'] = list(p.logprob_token_ids)
        if p.logit_bias:
            q['bias_ids'], q['bias_vals'] = [int(k) for k in p.logit_bias], [float(v) for v in p.logit_bias.values()]
        if p.allowed_token_ids is not None:
            q['allow_ids'] = sorted(set(p.allowed_token_ids))
        if p.bad_words_token_ids:
            q['bad_ids'] = [t for b in p.bad_words_token_ids for t in [*b, -1]]
        so = p.structured_outputs
        if so is not None and not so.all_constraints_none():
            kind, spec = get_structured_output_key(so)
            c = self.cfg.structured_outputs_config
            if so._backend != 'guidance':
                raise ValueError(f'structured outputs of the kind {so._backend} are not supported by this engine')
            text = await asyncio.to_thread(serialize_guidance_grammar, kind, spec, c.disable_any_whitespace, c.disable_additional_properties)
            files.append(await self.link.put(text.encode(), 'lark'))
            q.update(grammar_file=files[-1], grammar_scope='whole' if r.reasoning_ended else 'after')
        if len(ids) > 4096:
            files.append(await self.link.put(np.asarray(ids, np.int32).tobytes(), 'bin'))
            q['tokens_file'] = files[-1]
        else:
            q['tokens'] = ids
        return q, len(ids)

    async def _open(self, r, q, files):
        """Starts the request; images: the engine knows them by the hash of their pixels, they are only sent when it does not have them"""
        if not r.mm_features:
            return await self.link.open(q)
        px = [x for f in sorted(r.mm_features, key=lambda f: f.mm_position.offset) for x in await asyncio.to_thread(pictures, f)]
        hw, ids = [x.hw for x in px], [x.sha for x in px]
        q.update(image_ids=','.join(ids), image_hw=[v for x in hw for v in x])
        rd, w, a = await self._ask(q)
        if a.get('error') == 'need_images':
            w.close()
            parts, a = [], {}
            try:
                await self._bring(px, ids, hw, parts)
                rd, w, a = await self._ask(q)
                if a.get('error') == 'need_images':                 # one could not be encoded and is gone: say why
                    a['error'] = next((p.error for p in parts if p.error), 'an image was lost')
            finally:
                for p in parts:
                    p.end(a.get('event') == 'images')
        if a.get('event') == 'images':
            r.mm_features = None                                    # the pixels are not needed any more
            return rd, w
        w.close()
        raise ValueError('images refused: ' + str(a.get('error', 'no answer')))

    async def _ask(self, q):
        rd, w = await self.link.open(q)
        try:
            return rd, w, json.loads(await rd.readline() or b'{}')
        except BaseException:
            w.close()
            raise

    async def _bring(self, px, ids, hw, parts):
        """Brings the images of one request to the engine in parts. Over all requests at most IMG_BYTES of pixels are on their way or wait to be encoded there; more would use up the memory of Spark 1. One request after
        the other: two that are both half there could wait for each other for ever."""
        async with self.img_turn:
            k = 0
            while k < len(px):
                n = k + 1
                while n < len(px) and sum(6 * h * w for h, w in hw[k:n + 1]) <= IMG_BYTES // 2:
                    n += 1
                q = dict(op='images', image_ids=','.join(ids[k:n]), image_hw=[v for x in hw[k:n] for v in x])
                part = Part(self)
                parts.append(part)
                names = {}
                try:
                    tries = 0
                    while True:
                        rd, w, a = await self._ask(q)
                        if a.get('event') == 'images':
                            part.watch(rd, w)
                            break
                        w.close()
                        if a.get('error') == 'images_wait':         # somebody else sends images to this engine too
                            await asyncio.sleep(0.2)
                            continue
                        tries += 1
                        if a.get('error') != 'need_images' or not a.get('need') or tries > 5:
                            raise ValueError('images refused: ' + str(a.get('error', 'no answer')))
                        need = [i for i in a['need'] if i not in names]
                        size = sum(6 * hw[k + i][0] * hw[k + i][1] for i in need)
                        while self.img_used and self.img_used + size > IMG_BYTES:
                            if bad := next((p.error for p in parts if p.error), None):
                                raise ValueError('images refused: ' + bad)
                            self.img_room.clear()
                            await self.img_room.wait()
                        part.size += size
                        self.img_used += size
                        for i in need:
                            names[i] = await self.link.put(await asyncio.to_thread(px[k + i].data), 'bf16')
                        q['image_files'] = ','.join(names.get(i, '') for i in range(n - k))
                finally:
                    if names:
                        asyncio.get_running_loop().create_task(self.link.drop(list(names.values())))      # the engine has the files open; also when this request is cancelled
                k = n

    async def _run(self, r):
        rid, p, files, w = r.request_id, r.sampling_params, [], None
        try:
            q, n_prompt = await self._fields(r, files)
            rd, w = await self._open(r, q, files)
            seq = SimpleNamespace(sampling_params=p, output_token_ids=[], max_tokens=p.max_tokens or SEQ, num_output_tokens=0, num_tokens=n_prompt, status=None, stop_reason=None, pooling_params=None)
            first, cached = True, 0
            while True:
                lines = [await rd.readline()]
                while b'\n' in rd._buffer:                          # all tokens of a step come together
                    lines.append(await rd.readline())
                new, lps, end, last = [], [], None, None
                for line in lines:
                    e = json.loads(line) if line.strip() else {'error': 'the engine closed the connection'}
                    k = e.get('event')
                    if 'error' in e:
                        last = e['error']
                    elif k == 'prefill_done':
                        cached = int(e.get('prefix_reused') or 0)
                        if files:
                            await self.link.drop(files)
                            files.clear()
                    elif k == 'token' and end is None:
                        new.append(e['id'])
                        if 'lp' in e:
                            lps.append(e)
                        seq.output_token_ids.append(e['id'])
                        seq.num_output_tokens += 1
                        seq.num_tokens += 1
                        if check_stop(seq, self.max_len):
                            end = FINISH[seq.status]
                    elif k == 'done' and end is None:               # the engine ended before the official rule did
                        if e.get('finish_reason') == 'length':
                            end = FinishReason.LENGTH
                        else:
                            last = {'grammar_error': 'the output rule could not be kept', 'no_memory': 'the engine ran out of memory before this answer was complete'}.get(e.get('finish_reason'), 'the engine ended the answer')
                if new or end is not None:
                    o = EngineCoreOutput(request_id=rid, new_token_ids=new, finish_reason=end, stop_reason=seq.stop_reason)
                    if first:
                        o.prefill_stats = PrefillStats()
                        o.prefill_stats.set(n_prompt, min(cached, n_prompt), 0)
                        first = False
                    self.queue.put_nowait(EngineCoreOutputs(outputs=[o], packed_logprobs=pack(lps) if lps else None))
                if end is not None:
                    return
                if last is not None:
                    self._fail(rid, str(last)[:500])
                    return
        except asyncio.CancelledError:
            raise
        except (OSError, asyncio.TimeoutError, ValueError, KeyError) as e:
            print(f'[nc422] request {rid}: {e!r}', file=sys.stderr, flush=True)
            self._fail(rid, str(e)[:300] if isinstance(e, ValueError) else 'the engine cannot be reached')
        finally:
            if w is not None:
                w.close()                                           # the engine stops work for a client that is gone
            if files:
                asyncio.get_running_loop().create_task(self.link.drop(list(files)))


class Part:
    """Some images of one request. The engine keeps them for us while this connection is open. Their share of IMG_BYTES is given back when they are encoded or when nobody wants them any more"""
    def __init__(self, core):
        self.core, self.size, self.wanted, self.ready, self.error, self.w, self.task = core, 0, True, False, None, None, None

    def watch(self, rd, w):
        self.w = w
        self.task = asyncio.get_running_loop().create_task(self._watch(rd))

    async def _watch(self, rd):
        a = json.loads(await rd.readline() or b'{}')
        if a.get('event') != 'images_ready':
            self.error = str(a.get('error', 'the engine closed the connection'))
        self.ready, self.task = True, None
        self._back()
        if not self.wanted:
            self._close()

    def end(self, accepted):
        """accepted: the engine has the request itself, which keeps the images from now on; only the share is still open until they are encoded"""
        self.wanted = False
        if self.ready or not accepted:
            self._close()

    def _back(self):
        self.core.img_used -= self.size
        self.size = 0
        self.core.img_room.set()

    def _close(self):
        self._back()
        if self.task is not None:
            self.task.cancel()
        if self.w is not None:
            self.w.close()
            self.w = None


def name(hw, b):
    """What the engine knows an image by. It takes this for the image itself, so height, width and the form of the numbers belong to it: one colour in 56 x 112 and in 112 x 56 are the same bytes"""
    h = hashlib.sha256(b'nc422 image, CHW, BF16, %d x %d\n' % tuple(hw))
    h.update(b)
    return h.hexdigest()


class Picture:
    """The pixels of one image, BF16 as the engine wants them. In memory, or in a file without a name when more than PX_RAM of them wait (400 large images would be 6 GB)"""
    used, lock = 0, threading.Lock()

    def __init__(self, x):
        self.hw = [int(x.shape[1]), int(x.shape[2])]
        b = bf16(x)
        self.sha, self.size, self.b, self.f = name(self.hw, b), len(b), None, None
        with Picture.lock:
            if Picture.used + self.size <= PX_RAM:
                self.b = b
                Picture.used += self.size
        if self.b is None:
            self.f = tempfile.TemporaryFile(dir='/var/tmp')
            self.f.write(b)
            self.f.flush()

    def data(self):
        if self.b is not None:
            return self.b
        b = os.pread(self.f.fileno(), self.size, 0)
        if name(self.hw, b) != self.sha:
            raise OSError('an image could not be read back')
        return b

    def __del__(self):
        if getattr(self, 'b', None) is not None:
            with Picture.lock:
                Picture.used -= self.size


def bf16(x):
    return x.to(torch.bfloat16).contiguous().view(torch.int16).numpy().tobytes()


def pictures(f):
    """The images of one feature. The tensors stay referenced by the official code until the answer is over, so their memory is given back here; several answers to one prompt share the feature and what was made of it"""
    with TAKE:
        if not hasattr(f.data, 'nc422'):
            x = pixels(f)
            f.data.nc422 = [Picture(t) for t in x]
            for t in x:
                if t.untyped_storage().nbytes() == t.nbytes and t.untyped_storage().resizable():      # nobody else's numbers are in there
                    t.untyped_storage().resize_(0)
        return f.data.nc422


def pixels(f):
    """The processed pixels of one image as the official vision model gets them: tensors [3, h, w]"""
    x = f.data.get_data()
    x = x['images']
    return [x] if isinstance(x, torch.Tensor) and x.ndim == 3 else list(x)


def pack(lps):
    k = max(len(e.get('lp_top', [])) for e in lps) + 1
    ids, val, rank = np.zeros((len(lps), k), np.int64), np.full((len(lps), k), -np.inf, np.float32), np.zeros(len(lps), np.int64)
    for i, e in enumerate(lps):
        row = [(e['id'], e['lp'])] + [tuple(x) for x in e.get('lp_top', [])]
        for j, (t, v) in enumerate(row):
            ids[i, j], val[i, j] = t, -np.inf if v <= -9999 else v
        rank[i] = e.get('lp_rank', 1)
    return LogprobsLists(ids, val, rank, [0])


class Status:
    """ASGI middleware: GET /nc422/status -> what the engine says about itself (not part of the official server)"""
    core = None

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] == 'http' and scope['path'] == '/nc422/status' and scope['method'] == 'GET':
            b = json.dumps({'front_end': 'vllm-16916ca8', **(Status.core.state if Status.core else {})}).encode()
            await send({'type': 'http.response.start', 'status': 200, 'headers': [(b'content-type', b'application/json'), (b'content-length', str(len(b)).encode())]})
            await send({'type': 'http.response.body', 'body': b})
            return
        await self.app(scope, receive, send)


def install():
    """Puts SparkCore in the place of the official engine core and refuse() behind the official checks"""
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.v1.engine.async_llm import AsyncLLM

    def make(**kw):
        Status.core = SparkCore(**{k: v for k, v in kw.items() if k in ('vllm_config', 'renderer')})
        return Status.core
    EngineCoreClient.make_async_mp_client = staticmethod(make)
    for c in (ChatCompletionRequest, CompletionRequest, ResponsesRequest):
        def wrap(old):
            @functools.wraps(old)
            def to_sampling_params(self, *a, **k):
                p = old(self, *a, **k)
                refuse(p)
                return p
            return to_sampling_params
        c.to_sampling_params = wrap(c.to_sampling_params)
    # Images: the official code makes FP32 of all images of a request and rounds them to BF16 afterwards. Rounded one after the other the numbers are the same, but 60 large images need 1 GB instead of 5 GB.
    from vllm.transformers_utils.processors import pixtral as px

    def images(self, images, return_tensors=None, **kw):
        out = [torch.tensor(self.mm_encoder(px.ImageChunk(image=px.to_pil_image(i))).image).to(torch.bfloat16) for i in (images if isinstance(images, list) else [images])]
        if return_tensors == 'pt' and len({x.shape for x in out}) == 1:                       # what BatchFeature would do, without holding everything twice
            all_ = torch.empty(len(out), *out[0].shape, dtype=torch.bfloat16)
            for i in range(len(out)):
                all_[i], out[i] = out[i], None
            out = all_
        return px.BatchFeature({'images': out}, tensor_type=return_tensors)
    px.MistralCommonImageProcessor.__call__ = images
    # The official parser compiles a pattern for each of the 1,000 special tokens for every request (0.4 s of CPU here). The result depends on the parser's settings and the vocabulary only and is never changed: keep it.
    from vllm.parser.engine import streaming_parser_engine as spe
    build, kept = spe._build_drop_info, {}

    def drop_info(config, tokenizer):
        key = (id(tokenizer), tuple((t.name, t.pattern.pattern, t.pattern.flags, t.is_literal, getattr(t, 'literal', None), getattr(t, 'priority', None)) for t in config.terminal_defs),
               frozenset(config.token_id_terminals.values()), frozenset(config.terminal_literals), frozenset(config.preserve_tokens))
        if key not in kept:
            kept[key] = (build(config, tokenizer), tokenizer)       # the tokenizer is kept so that its id stays its own
        return kept[key][0]
    spe._build_drop_info = drop_info
    health = AsyncLLM.check_health

    async def check_health(self):
        await health(self)
        if not self.engine_core.ready:
            raise EngineDeadError()
    AsyncLLM.check_health = check_health
