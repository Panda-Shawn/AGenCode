#!/usr/bin/env python3
"""Launch agent-driven code policy development for one task (paper, Section IV-A).

The agents (Claude Code, headless) run in a bubblewrap sandbox:
  /task         read-only task package (held-out content removed, see tasks/<task>/develop.json)
  /development  read-only training data (optional, --train-root)
  /work         writable workspace; the final artifact is /work/policy.py
Network access is allowed. Sessions restart after a time limit, a context overflow or a transient API error
until the agents finish or the API budget is spent; the final artifact is then copied to <run>/frozen/.

Example:
  cp develop/api.example.json develop/api.json      # fill in api_key
  python develop/launch.py --task tasks/dexterous_grasping --run runs/grasp_01 \
      --train-root /data/tro_train --bind /opt/isaac-sim-env \
      --env SIM_PYTHON=/opt/isaac-sim-env/bin/python --env POLICY_PYTHON=/opt/policy-env/bin/python
"""
import argparse, fnmatch, hashlib, json, os, re, shutil, signal, subprocess, sys, time, uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TOOLS = ['Bash', 'Read', 'Write', 'Edit', 'Glob', 'Grep', 'Agent', 'Task', 'SendMessage', 'ListAgents', 'TaskStop',
         'WebSearch', 'WebFetch']
TRANSIENT = {429, 500, 502, 503, 504, 529}
CONTINUATION = ('\nThis is a continuation of an earlier development session that ended before completion '
                '({reason}). Your previous files are in /work. Read your notes and /work/STOPPING.md if present, '
                'then continue development under the same rules and budget.\n')


def prompt_text(task_spec, num_agents, budget, spent):
    tpl = (REPO / 'prompts/prompt_template.md').read_text()
    body = re.search(r'```text\n(.*?)```', tpl, re.S).group(1)
    body = (body.replace('{num_agents}', str(num_agents)).replace('{taskcode_path}', task_spec['readme'])
            .replace('task instances [objects, scenes, environments, robot embodiments]', task_spec['instance_type']))
    stop = re.search(r'```text\n(.*?)```', (REPO / 'prompts/stopping_criteria.md').read_text(), re.S).group(1)
    return (body + '\n' + stop + f'\nAPI cost budget for this experiment: USD {budget:.2f} total; USD {spent:.4f} '
            f'already recorded; USD {max(0, budget - spent):.4f} remaining at this session start. '
            'This budget does not reset between sessions.\n')


def hidden(rel, patterns):
    return any(fnmatch.fnmatch(rel, p) or fnmatch.fnmatch(rel.split('/')[0], p) or
               any(fnmatch.fnmatch('/'.join(rel.split('/')[:i]), p) for i in range(1, rel.count('/') + 2))
               for p in patterns)


def copy_task(src, dst, patterns):
    """Development view of the task package: everything except held-out content and local environments."""
    n = 0
    for p in sorted(src.rglob('*')):
        rel = p.relative_to(src).as_posix()
        if p.is_dir() or '__pycache__' in rel or '/.venv' in '/' + rel or hidden(rel, patterns):
            continue
        q = dst / rel; q.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, q); n += 1
        if p.suffix == '.sh': q.chmod(0o755)
    return n


def sandbox(a, run, profile, env_extra):
    cmd = ['bwrap', '--unshare-user', '--unshare-ipc', '--unshare-uts', '--die-with-parent', '--new-session']
    for p in ['/usr', '/etc', '/opt', '/sys']:
        if Path(p).exists(): cmd += ['--ro-bind', p, p]
    for p in ['/bin', '/sbin', '/lib', '/lib64']:
        if Path(p).is_symlink(): cmd += ['--symlink', os.readlink(p), p]
        elif Path(p).exists(): cmd += ['--ro-bind', p, p]
    for p in ['/run/systemd/resolve']:
        if Path(p).exists(): cmd += ['--ro-bind', p, p]
    cmd += ['--proc', '/proc', '--dev-bind', '/dev', '/dev', '--tmpfs', '/tmp',
            '--ro-bind', str(run / 'task'), '/task', '--bind', str(run / 'workspace'), '/work',
            '--ro-bind', str(run / 'runner'), '/runner', '--ro-bind', str(run / 'auth'), '/auth',
            '--bind', str(profile), '/profile', '--ro-bind', str(Path(a.claude).resolve()), '/runner_bin/claude']
    if a.train_root: cmd += ['--ro-bind', str(Path(a.train_root).resolve()), '/development']
    for b in a.bind:
        b = str(Path(b).resolve()); cmd += ['--ro-bind', b, b]
    env = dict(PATH='/usr/local/bin:/usr/bin:/bin', HOME='/work', LANG='C.UTF-8', PYTHONDONTWRITEBYTECODE='1',
               XDG_CACHE_HOME='/work/.cache', CLAUDE_CONFIG_DIR='/profile', OMNI_KIT_ACCEPT_EULA='YES',
               CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1', CLAUDE_CODE_SUBAGENT_MODEL=a.api['model'],
               CLAUDE_CODE_MAX_CONCURRENT_SUBAGENTS=str(max(1, a.num_agents - 1)), CLAUDE_CODE_MAX_SUBAGENT_SPAWN_DEPTH='1')
    if a.api.get('base_url'): env['ANTHROPIC_BASE_URL'] = a.api['base_url']
    if a.gpus: env.update(CUDA_VISIBLE_DEVICES=a.gpus)
    env.update(env_extra)
    cmd += ['--clearenv', '--chdir', '/work']
    for k, v in env.items(): cmd += ['--setenv', k, v]
    return cmd


def read_events(path):
    out = []
    for line in path.read_text(errors='ignore').splitlines():
        try: out.append(json.loads(line))
        except ValueError: pass
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--task', required=True, help='tasks/<task>')
    ap.add_argument('--run', required=True, help='new run directory')
    ap.add_argument('--train-root', help='training data, mounted read-only at /development')
    ap.add_argument('--api', default=str(REPO / 'develop/api.json'), help='API configuration (see api.example.json)')
    ap.add_argument('--num-agents', type=int, default=3)
    ap.add_argument('--budget-usd', type=float, default=100.0, help='total API budget across sessions')
    ap.add_argument('--session-hours', type=float, default=6.0, help='wall-clock limit per session')
    ap.add_argument('--max-sessions', type=int, default=13)
    ap.add_argument('--gpus', default='', help='CUDA_VISIBLE_DEVICES inside the sandbox')
    ap.add_argument('--bind', action='append', default=[], help='extra read-only path (simulator / Python env)')
    ap.add_argument('--env', action='append', default=[], help='extra KEY=VALUE inside the sandbox')
    ap.add_argument('--claude', default=shutil.which('claude') or 'claude', help='Claude Code executable (native build)')
    ap.add_argument('--resume', action='store_true', help='continue an existing run directory')
    a = ap.parse_args()
    a.api = json.loads(Path(a.api).read_text())
    if not a.api.get('api_key') or a.api['api_key'].startswith('sk-ant-...'):
        sys.exit(f'Fill in api_key in {ap.get_default("api")} (copy develop/api.example.json).')
    task = (REPO / a.task).resolve() if not Path(a.task).is_absolute() else Path(a.task)
    spec = json.loads((task / 'develop.json').read_text())
    run = Path(a.run).resolve()
    env_extra = dict(spec.get('env', {}), **dict(e.split('=', 1) for e in a.env))

    if not a.resume:
        if run.exists(): sys.exit(f'{run} exists; use a new run directory or --resume')
        for d in ['workspace', 'sessions', 'runner', 'auth', 'frozen']: (run / d).mkdir(parents=True)
        n = copy_task(task / 'task', run / 'task', spec.get('hidden', []))
        (run / 'config.json').write_text(json.dumps(dict(task=str(task.relative_to(REPO)), num_agents=a.num_agents,
            budget_usd=a.budget_usd, session_hours=a.session_hours, model=a.api['model'], effort=a.api['effort'],
            train_root=a.train_root, task_files=n, hidden=spec.get('hidden', [])), indent=1))
        print(f'task view: {n} files ({len(spec.get("hidden", []))} held-out patterns removed)')
    key = run / 'auth/api_key.txt'; key.write_text(a.api['api_key']); key.chmod(0o600)
    (run / 'runner/settings.json').write_text(json.dumps(dict(
        apiKeyHelper='cat /auth/api_key.txt', autoMemoryEnabled=False,
        permissions=dict(defaultMode='dontAsk', allow=TOOLS, deny=['Read(/auth/**)']))))

    spent = sum(json.loads(p.read_text()).get('cost_usd') or 0 for p in run.glob('sessions/*/exit.json'))

    def freeze(sid, stop):
        """Copy the current artifacts to <run>/frozen/ with their hashes; called on every exit path."""
        manifest = dict(session_id=sid, spent_usd=round(spent, 4), stop=stop, files={})
        for name in spec['artifacts'] + spec.get('optional_artifacts', []):
            p = run / 'workspace' / name
            if p.is_file():
                shutil.copyfile(p, run / 'frozen' / name)
                manifest['files'][name] = hashlib.sha256(p.read_bytes()).hexdigest()
        (run / 'frozen/manifest.json').write_text(json.dumps(manifest, indent=1))
        return manifest

    def stop(sid, message):
        m = freeze(sid, message)
        sys.exit(message + (f' Last policy frozen in {run / "frozen"}.' if spec['artifacts'][0] in m['files'] else ''))

    reason = None; sid = None
    for attempt in range(len(list(run.glob('sessions/*'))), a.max_sessions):
        if spent >= a.budget_usd: stop(sid, f'API budget exhausted (USD {spent:.2f}).')
        sid = str(uuid.uuid4()); folder = run / 'sessions' / f'{attempt:02d}_{sid}'; profile = folder / 'profile'
        profile.mkdir(parents=True)
        prompt = prompt_text(spec, a.num_agents, a.budget_usd, spent) + (CONTINUATION.format(reason=reason) if reason else '')
        (folder / 'prompt.md').write_text(prompt)
        cmd = sandbox(a, run, profile, env_extra) + ['--', '/runner_bin/claude', '-p', '--model', a.api['model'],
              '--effort', a.api['effort'], '--session-id', sid, '--permission-mode', 'dontAsk', '--setting-sources', '',
              '--settings', '/runner/settings.json', '--no-session-persistence', '--output-format', 'stream-json',
              '--verbose', '--max-budget-usd', f'{max(.01, a.budget_usd - spent):.2f}']
        print(f'session {attempt}: {sid} (spent USD {spent:.2f})', flush=True)
        t0 = time.monotonic(); timeout = False
        with (folder / 'events.jsonl').open('w') as out, (folder / 'stderr.log').open('w') as err:
            child = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=out, stderr=err, text=True, start_new_session=True)
            child.stdin.write(prompt); child.stdin.close()
            while child.poll() is None:
                if time.monotonic() - t0 > a.session_hours * 3600:
                    os.killpg(child.pid, signal.SIGTERM); timeout = True
                    try: child.wait(timeout=15)
                    except subprocess.TimeoutExpired: os.killpg(child.pid, signal.SIGKILL)
                    break
                time.sleep(5)
        events = read_events(folder / 'events.jsonl'); results = [e for e in events if e.get('type') == 'result']
        # A session that never reported a result has an unknown cost (recorded as null, not zero).
        cost = sum(float(r.get('total_cost_usd') or 0) for r in results) if results else None; spent += cost or 0
        (folder / 'exit.json').write_text(json.dumps(dict(returncode=child.returncode, timeout=timeout, cost_usd=cost)))
        if cost is None: print('  warning: session reported no cost; spending may be underestimated', flush=True)
        ok = results and not results[-1].get('is_error') and not timeout
        if ok:
            final = run / 'workspace' / spec['artifacts'][0]
            if not final.is_file(): stop(sid, f'Agents finished without {final}; inspect {folder}.')
            freeze(sid, 'agents finished')
            print(f'policy frozen: {run / "frozen"} (USD {spent:.2f})'); return
        status = [e.get('api_error_status') or e.get('error_status') for e in events if e.get('subtype') == 'api_retry']
        text = json.dumps(results[-1]) if results else (folder / 'stderr.log').read_text(errors='ignore')
        if any(r.get('subtype') == 'error_max_budget_usd' for r in results): stop(sid, f'API budget exhausted (USD {spent:.2f}).')
        if timeout: reason = 'session time limit reached'
        elif re.search(r'context|prompt is too long', text, re.I): reason = 'context limit reached'
        elif (status and status[-1] in TRANSIENT) or any(str(c) in text for c in TRANSIENT): reason = 'transient API error'
        else: stop(sid, f'Session ended with an error; inspect {folder}.')
        print(f'  restarting: {reason}', flush=True); time.sleep(0 if 'API' not in reason else min(600, 30 * 2 ** attempt))
    stop(sid, 'Maximum number of sessions reached.')


if __name__ == '__main__':
    main()
