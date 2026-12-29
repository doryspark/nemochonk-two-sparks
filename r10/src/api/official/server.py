"""python server.py [vllm serve options]: the official server (vLLM 16916ca8) with NemoChonk on the two Sparks behind it. Options that are given here again replace the ones below."""
import os, sys
from pathlib import Path

os.environ.update({k: v for k, v in dict(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1', CUDA_VISIBLE_DEVICES='', VLLM_TARGET_DEVICE='cpu').items() if k not in os.environ})
os.environ.setdefault('OMP_NUM_THREADS', '2')
if 'MALLOC_MMAP_THRESHOLD_' not in os.environ:                      # memory of pictures goes back to the system at once (glibc would keep it); it reads this only when a process starts
    os.environ['MALLOC_MMAP_THRESHOLD_'] = str(1 << 20)
    os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), os.environ.get('NC422_VLLM', str(HERE.parents[2] / 'official/vllm'))]

ARGS = ['--served-model-name', 'NemoChonk-Flash-422B-A24B-Preview', '--host', '127.0.0.1', '--port', os.environ.get('NC422_API_PORT', '8422'),
        # as in the official README for Flash
        '--tokenizer-mode', 'mistral', '--config-format', 'mistral', '--reasoning-parser', 'mistral', '--tool-call-parser', 'mistral', '--enable-auto-tool-choice', '--max-model-len', '1048576',
        # our engine has llguidance only. The official default 'auto' uses it for tools and response_format, but xgrammar for structured_outputs with regex / choice / json / grammar
        '--structured-outputs-config', '{"backend": "guidance"}',
        # nothing is loaded here; images are always handed over whole; one process
        '--load-format', 'dummy', '--dtype', 'bfloat16', '--mm-processor-cache-gb', '0', '--api-server-count', '1', '--max-num-seqs', os.environ.get('NC422_MAX_CONCURRENT', '32'), '--middleware', 'spark_core.Status', '--middleware', 'door.Door', '--middleware', 'compat.Compat']

if __name__ == '__main__':
    import compat
    compat.names()                                                  # a wrong name stops the start
    import spark_core
    spark_core.install()
    from vllm.entrypoints.cli.main import main
    model = os.environ.get('NC422_MODEL_META', str(HERE.parents[2] / 'official/model_meta'))
    sys.argv = ['vllm', 'serve', model] + ARGS + sys.argv[1:]
    main()
