"""Headless `setup` commands: toolchain status plus install/fetch/build.

Every command supports --json: progress text goes to stderr and exactly one
JSON object is printed to stdout ({"ok": true, ...}; on error {"ok": false,
"error": ...} with exit code 2). Nothing ever reads stdin. Actions that
install, clone or build require --yes; without it the plan (fixed argv
commands) is printed and nothing runs.
"""
import json
import platform
import sys
from pathlib import Path

from . import bundled, deps as qdeps, engine, paths as qpaths
from . import setup as qsetup

EXIT_OK = 0
EXIT_ERROR = 2


def _err(msg):
    print(msg, file=sys.stderr)


def _emit(obj, as_json, text=None):
    if as_json:
        print(json.dumps(obj, ensure_ascii=False))
    elif text is not None:
        print(text)
    return EXIT_OK


def _root(args):
    return Path(args.root) if getattr(args, 'root', None) else qpaths.engine_dir()


# -------------------------------------------------------------------- status
def _tool(name):
    path = qsetup.tool_path(name)
    if not path:
        return None
    return {'path': path, 'version': qsetup.tool_version(name)}


def _llama_info(root):
    target = root / qdeps.LLAMA_DIR
    head = qsetup.git_head(target) if (target / '.git').exists() else None
    if not target.exists():
        state = 'missing'
    elif not (target / '.git').exists():
        state = 'warn'
    elif head == qdeps.LLAMA_COMMIT:
        state = 'ok'
    else:
        state = 'warn'
    return {'path': target.as_posix(), 'head': head, 'pinned': qdeps.LLAMA_COMMIT, 'state': state}


def _gguf_ready(root):
    try:
        _manifest, entries = bundled.load_bundled(root.as_posix())
    except (ValueError, OSError):
        return False
    return any(e.get('present') for e in entries.values())


def cmd_status(args):
    root = _root(args)
    packages = {name: qsetup.package_version(name) for name in qdeps.INSTALLABLE}
    binary = qsetup.engine_binary(root)
    nvcc = qsetup.nvcc_path()
    rows = qsetup.collect_status(root)
    out = {
        'ok': True,
        'command': 'setup status',
        'platform': sys.platform,
        'python': {'executable': sys.executable, 'version': platform.python_version()},
        'packages': packages,
        'tools': {'git': _tool('git'), 'cmake': _tool('cmake'), 'nvcc': _tool('nvcc') or (
            {'path': nvcc, 'version': None} if nvcc else None)},
        'llama': _llama_info(root),
        'engine': {'path': (root / qdeps.ENGINE_BIN).as_posix(), 'present': binary is not None},
        'gpu': engine.gpu_info(),
        'ready': {
            'gguf': _gguf_ready(root),
            'checkpoints': all(qsetup.package_version(n) for n in qsetup.CHECKPOINT_PACKAGES),
            'cuda': bool(nvcc) or sys.platform == 'darwin',
        },
        'rows': rows,
    }
    lines = [f"platform: {out['platform']}  python: {out['python']['executable']}"]
    for row in rows:
        lines.append(f"  {row['name']:<10} {row['state']:<8} {row['summary']}")
    ready = out['ready']
    lines.append(f"ready: gguf={ready['gguf']} checkpoints={ready['checkpoints']} cuda={ready['cuda']}")
    return _emit(out, args.json, '\n'.join(lines))


# ------------------------------------------------------------------- actions
def _plan_commands(args, root):
    """Fixed argv lists an action would run, without running anything."""
    if args.setup_cmd == 'install':
        if args.transformers:
            return [qsetup.install_argv(qsetup.CHECKPOINT_PACKAGES)]
        missing = [n for n in qdeps.INSTALLABLE if qsetup.package_version(n) is None]
        return [qsetup.install_argv(missing)] if missing else []
    if args.setup_cmd == 'fetch':
        target = root / qdeps.LLAMA_DIR
        return [['git', 'clone', qdeps.LLAMA_REPO, str(target)],
                ['git', '-C', str(target), 'checkout', '--detach', qdeps.LLAMA_COMMIT]]
    if args.setup_cmd == 'build':
        cuda = args.build_mode != 'cpu'
        configure, build = qsetup.build_argv(root, cuda)
        return [configure, build]
    return []


def _run_action(args, root):
    if args.setup_cmd == 'install':
        if args.transformers:
            return qsetup.install_transformers(_err)
        return qsetup.install_python(log=_err)
    if args.setup_cmd == 'fetch':
        return qsetup.fetch_llama(root, log=_err)
    cuda = args.build_mode != 'cpu'
    return qsetup.build_engine(root, cuda, log=_err)


def cmd_action(args):
    root = _root(args)
    if args.setup_cmd == 'build' and args.build_mode == 'metal' and sys.platform != 'darwin':
        raise qsetup.DependencyError('--metal is only available on macOS; use --cpu or --cuda')
    commands = _plan_commands(args, root)
    base = {'ok': True, 'command': f'setup {args.setup_cmd}', 'commands': commands}
    if not args.yes:
        out = dict(base, action='plan')
        lines = [f"plan: setup {args.setup_cmd}  ({len(commands)} command(s))"]
        for cmd in commands:
            lines.append('  ' + ' '.join(cmd))
        lines.append('re-run with --yes to execute')
        return _emit(out, args.json, '\n'.join(lines))
    result = _run_action(args, root)
    out = dict(base, action=args.setup_cmd, result=result)
    return _emit(out, args.json, str(result))


# ------------------------------------------------------------------ parser/dispatch
def add_parsers(sub):
    p = sub.add_parser('setup', help='toolchain status: install packages, fetch llama.cpp, build engine')
    ss = p.add_subparsers(dest='setup_cmd', required=True)
    q = ss.add_parser('status', help='packages, tools, llama.cpp, engine, GPU and readiness')
    q.add_argument('--root', default=None, metavar='DIR')
    q.add_argument('--json', action='store_true')
    q = ss.add_parser('install', help='pip install the fixed Python packages (needs --yes)')
    q.add_argument('--transformers', action='store_true', help='install torch/transformers/safetensors/accelerate')
    q.add_argument('--root', default=None, metavar='DIR')
    q.add_argument('--yes', action='store_true')
    q.add_argument('--json', action='store_true')
    q = ss.add_parser('fetch', help='clone the pinned llama.cpp into third_party/ (needs --yes)')
    q.add_argument('--root', default=None, metavar='DIR')
    q.add_argument('--yes', action='store_true')
    q.add_argument('--json', action='store_true')
    q = ss.add_parser('build', help='build qc_logits with CMake (needs --yes)')
    g = q.add_mutually_exclusive_group(required=True)
    g.add_argument('--cpu', dest='build_mode', action='store_const', const='cpu')
    g.add_argument('--cuda', dest='build_mode', action='store_const', const='cuda')
    g.add_argument('--metal', dest='build_mode', action='store_const', const='metal')
    q.add_argument('--root', default=None, metavar='DIR')
    q.add_argument('--yes', action='store_true')
    q.add_argument('--json', action='store_true')


_HANDLERS = {
    'status': cmd_status,
    'install': cmd_action,
    'fetch': cmd_action,
    'build': cmd_action,
}


def dispatch(args, argv):
    """Run a setup subcommand; None when the command is not ours."""
    if args.cmd != 'setup':
        return None
    handler = _HANDLERS.get(getattr(args, 'setup_cmd', None))
    if handler is None:
        return None
    try:
        return handler(args)
    except (qsetup.DependencyError, ValueError, RuntimeError, OSError) as exc:
        if getattr(args, 'json', False):
            print(json.dumps({'ok': False, 'error': str(exc)}, ensure_ascii=False))
        else:
            _err(f'error: {exc}')
        return EXIT_ERROR
