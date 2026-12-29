import json, subprocess, spark
def rpc_stream(req_obj: dict):
    payload = json.dumps(req_obj, separators=(',', ':')) + '\n'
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
    import shlex
    proc = subprocess.Popen(
        spark.ssh_cmd(1) + ['python3 -u -c ' + shlex.quote(py_bridge)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    proc.stdin.write(payload.encode())
    proc.stdin.close()
    for line in proc.stdout:
        yield json.loads(line.decode())
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"RPC bridge failed rc={proc.returncode}: {proc.stderr.read().decode(errors='replace')}")
