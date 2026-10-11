"""Pinned Docker lab lifecycle. No arbitrary targets, mounts or published ports."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / 'derived' / 'lab'
LOCK = json.loads((ROOT / 'sources.lock.json').read_text(encoding='utf-8'))
NETWORK = 'diploma-lab-internal'
LABEL = 'org.diploma-bratan.lab'
NAMES = {'pygoat': 'diploma-lab-pygoat', 'dvwa': 'diploma-lab-dvwa',
         'juice_shop': 'diploma-lab-juice-shop', 'dvga': 'diploma-lab-dvga', 'database': 'diploma-lab-db'}


def docker(*args, capture=False, check=True):
    result = subprocess.run(['docker', *args], check=check, text=True,
                            stdout=subprocess.PIPE if capture else None,
                            stderr=subprocess.PIPE if capture else None)
    return result.stdout.strip() if capture else result


def inspect(name):
    result = subprocess.run(['docker', 'inspect', name], capture_output=True, text=True)
    return json.loads(result.stdout)[0] if result.returncode == 0 else None


def owned(name):
    info = inspect(name)
    if info and info['Config'].get('Labels', {}).get(LABEL) != 'true':
        raise RuntimeError(f'Refusing to touch an existing container not owned by this lab: {name}')
    return info


def start():
    existing = subprocess.run(['docker', 'network', 'inspect', NETWORK], capture_output=True, text=True)
    if existing.returncode == 0:
        net = json.loads(existing.stdout)[0]
        if not net['Internal']:
            raise RuntimeError('Lab network must be internal')
    else:
        docker('network', 'create', '--internal', '--label', LABEL + '=true', NETWORK)
    for key in ['database', 'pygoat', 'dvwa', 'juice_shop', 'dvga']:
        name = NAMES[key]
        info = owned(name)
        image = LOCK['images'][key]
        if info:
            if info['Config']['Image'] != image or info['HostConfig'].get('Binds') or info['HostConfig'].get('PortBindings'):
                raise RuntimeError(f'Unexpected image, host mount or published port: {name}')
            if NETWORK not in info['NetworkSettings']['Networks']:
                raise RuntimeError(f'Container is outside the isolated lab network: {name}')
            docker('start', name)
            continue
        docker('pull', image)
        options = ['run', '-d', '--name', name, '--label', LABEL + '=true', '--network', NETWORK]
        if key == 'database':
            options += ['-e', 'MYSQL_ROOT_PASSWORD=dvwa', '-e', 'MYSQL_DATABASE=dvwa',
                        '-e', 'MYSQL_USER=dvwa', '-e', 'MYSQL_PASSWORD=p@ssw0rd']
        elif key == 'dvwa':
            options += ['-e', 'DB_SERVER=' + NAMES['database']]
        elif key == 'dvga':
            options += ['-e', 'WEB_HOST=0.0.0.0']
        options += [image]
        if key == 'pygoat':
            options += ['sleep', 'infinity']
        docker(*options)
    # Seed one normal account and one SQL lab account; application handlers are untouched.
    seed = "from django.contrib.auth.models import User; from introduction.models import login; User.objects.filter(username='labuser').exists() or User.objects.create_user('labuser','lab@example.invalid','LabPass2026!'); login.objects.get_or_create(user='admin', defaults={'password':'correct-lab-password'})"
    docker('exec', '-w', '/app/pygoat', NAMES['pygoat'], 'python', 'manage.py', 'shell', '-c', seed)
    # runserver is launched once; a repeat invocation first checks that it is alive.
    probe = "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/',timeout=2)"
    alive = subprocess.run(['docker', 'exec', NAMES['pygoat'], 'python', '-c', probe], capture_output=True)
    if alive.returncode:
        docker('exec', '-d', '-w', '/app/pygoat', NAMES['pygoat'], 'python', 'manage.py',
               'runserver', '0.0.0.0:8000', '--noreload')
    docker('exec', NAMES['dvwa'], 'php', '-r',
           "file_put_contents('/var/www/html/lab-canary.txt', 'LAB_CANARY_20261011');")
    check = "import urllib.request; urls=['http://127.0.0.1:8000/','http://diploma-lab-dvwa/','http://diploma-lab-juice-shop:3000/','http://diploma-lab-dvga:5013/']; [urllib.request.urlopen(u,timeout=3).close() for u in urls]"
    for _ in range(20):
        ready = subprocess.run(['docker', 'exec', NAMES['pygoat'], 'python', '-c', check], capture_output=True)
        if ready.returncode == 0:
            break
        time.sleep(2)
    else:
        raise RuntimeError('One or more upstream applications failed to become ready')
    verify_runtime_sources()


def verify_runtime_sources():
    for app, metadata in LOCK['apps'].items():
        for path, expected in metadata.get('runtime_files_sha256', {}).items():
            actual = docker('exec', NAMES[app], 'sha256sum', path, capture=True).split()[0]
            if actual != expected:
                raise RuntimeError(f'Upstream source checksum mismatch: {app}: {path}')


def collect():
    for name in NAMES.values():
        if not owned(name):
            raise RuntimeError('Start the pinned lab before collecting')
    verify_runtime_sources()
    docker('cp', str(ROOT / 'collect.py'), NAMES['pygoat'] + ':/tmp/diploma-lab-collect.py')
    docker('exec', NAMES['pygoat'], 'python', '/tmp/diploma-lab-collect.py')
    # Preserve the original queue already handed to reviewers. A new capture is a
    # new data version, with fresh CSRF/session tokens and a new evidence hash.
    capture_dir = OUT / 'captures' / time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    capture_dir.mkdir(parents=True, exist_ok=False)
    docker('cp', NAMES['pygoat'] + ':/tmp/diploma-lab-output/.', str(capture_dir))
    summary = json.loads((capture_dir / 'summary.json').read_text(encoding='utf-8'))
    print('Private review queue:', capture_dir / 'review_requests.jsonl')
    if summary['failures']:
        raise RuntimeError('Collection is incomplete; inspect the aggregate summary')


def stop():
    for name in NAMES.values():
        if owned(name):
            docker('stop', name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['start', 'collect', 'stop', 'verify'])
    args = parser.parse_args()
    {'start': start, 'collect': collect, 'stop': stop, 'verify': verify_runtime_sources}[args.action]()


if __name__ == '__main__':
    main()
