"""SSH command that reaches GB10 system 1. The front end (src/api/official/link.py) loads this file."""
import os

NAME = {1: '"$(hostname -s)"'}  # link.py compares this with the remote host name. Set your own name here to insist on one machine.


def ssh_cmd(i):
    if i != 1:
        raise ValueError('the front end only talks to system 1')
    host = os.environ.get('NC422_SSH_1', 'spark-1')
    if not host or host.startswith('-'):
        raise ValueError('NC422_SSH_1 is not a host name')
    options = ('BatchMode=yes', 'StrictHostKeyChecking=yes', 'ConnectTimeout=9', 'ServerAliveInterval=6',
               'ServerAliveCountMax=10', 'ForwardAgent=no', 'ClearAllForwardings=yes', 'LogLevel=ERROR')
    return ['ssh', '-T'] + [x for o in options for x in ('-o', o)] + [host]
