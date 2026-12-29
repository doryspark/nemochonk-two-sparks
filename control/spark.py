"""Use an existing SSH alias for node 1. All host details stay outside the project."""
import os
import shlex
import subprocess


def ssh_cmd(node):
    return ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
            '-o', 'ForwardAgent=no', '-o', 'ConnectTimeout=10', '--',
            os.environ.get(f'NC422_SSH_{node}', f'spark-{node}')]


def run_remote(node, script, timeout=120, check=True):
    return subprocess.run(ssh_cmd(node) + ['umask 077 && bash -s'], input=script.encode(),
                          capture_output=True, timeout=timeout, check=check)


def upload_bytes(node, path, data, timeout=120):
    if not path.startswith('/dev/shm/nc422_') or '/' in path[len('/dev/shm/'):]:
        raise ValueError('Expected a temporary input in shared memory')
    subprocess.run(ssh_cmd(node) + ['umask 077 && set -C && cat > ' + shlex.quote(path)],
                   input=data, capture_output=True, timeout=timeout, check=True)
