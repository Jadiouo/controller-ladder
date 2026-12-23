"""spike20 pre-specification lock (model: spike19/lock19.py). The result depends on more than spike20/*.py: the pipeline modules, the arena engine, the tuned R0 configuration, the frozen nets and the calibration constants.
LOCK PROCEDURE (done by hand by the author before the formal run; never by this code, never by the run script):
  1. the author fixes the card -> paste it into docs/03_hypotheses.md as section '## v12 ...' (to the end of the file); commit everything listed by `lock20.py paths` in ONE commit -> hash H.
  2. `lock20.py write` creates results/spike20/lock.json = {commit, card sha256 (the section from '## v12' up to the next '## ' heading or the end of the file), sha256 of EVERY input file (content, not git metadata), sha256 of the sorted listing}; an existing lock file is never overwritten.
  3. run20.py formal calls `lock20.verify()` first (c20.enable_formal does it again before the seed guard is opened): the lock file must exist and match; H must be an ancestor of HEAD; no input path may differ between H and HEAD; the working tree of every input path must be clean;
     the card section and every input file must hash to the stored values. Any mismatch (or no lock file at all): refuse to run.
In this repository the rule card is not included and results/spike20/lock.json holds only the sha256 values: verify() then prints a note and skips the comparison.
usage: lock20.py paths | write [--out file] | verify [--lock file]"""
import os, sys, subprocess, hashlib, json
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
CARD_FILE = 'docs/03_hypotheses.md'; CARD_HEAD = '## v12'; LOCK = 'results/spike20/lock.json'
INPUTS = ['spike09a', 'spike09b', 'spike10a', 'spike10b', 'spike11a', 'spike13b', 'spike14a', 'spike15c', 'spike15d', 'spike19', 'spike20', 'arena', 'results/spike10b', 'results/spike15c/models', 'results/spike17a/calib.json', 'results/spike09a/robust.json',
          'results/spike19/calib.json', 'results/spike19/tune_full_dt4.json', 'requirements-lock.txt', 'pyproject.toml']          # the card is covered by its own section hash (CARD_FILE is not an input path: other sections of the file may change)
def git(*a): return subprocess.run(['git', *a], capture_output=True, text=True, cwd=ROOT).stdout
def card_text(card_head=CARD_HEAD):
    t = open(os.path.join(ROOT, CARD_FILE), encoding='utf-8').read(); i = 0 if t.startswith(card_head) else t.find('\n' + card_head) + 1
    if i <= 0 and not t.startswith(card_head): raise ValueError(f'no "{card_head}" section in {CARD_FILE}')
    j = t.find('\n## ', i + 1)                      # the section ends at the next level-2 heading or at the end of the file
    return (t[i:] if j < 0 else t[i:j]).rstrip('\n') + '\n'
def sha(b): return hashlib.sha256(b).hexdigest()
def files():
    out = []
    for p in INPUTS:
        a = os.path.join(ROOT, p)
        if os.path.isfile(a): out.append(p)
        elif os.path.isdir(a):
            for d, ds, fs in os.walk(a):
                ds[:] = sorted(x for x in ds if x not in ('__pycache__', '.pytest_cache'))
                for f in sorted(fs):
                    if not f.endswith('.pyc') and not f.startswith('MUJOCO_LOG'): out.append(os.path.relpath(os.path.join(d, f), ROOT))
        else: out.append(p)                          # missing input path: listed with a sentinel hash so that the lock fails loudly
    return sorted(set(out))
def hashes(): return {p: (sha(open(os.path.join(ROOT, p), 'rb').read()) if os.path.isfile(os.path.join(ROOT, p)) else 'MISSING') for p in files()}
def listing(h): return ''.join(f'{v}  {k}\n' for k, v in sorted(h.items()))
def current(card_head=CARD_HEAD):
    h = hashes(); return dict(card_head=card_head, commit=git('rev-parse', 'HEAD').strip(), card_sha256=sha(card_text(card_head).encode('utf-8')), inputs_sha256=sha(listing(h).encode()), n_files=len(h), files=h)
def verify(lock_path=None, card_head=CARD_HEAD):
    """list of error strings; empty = the lock is complete and matches the current files"""
    lp = lock_path or os.path.join(ROOT, LOCK)
    if not os.path.exists(lp): return [f'lock file {os.path.relpath(lp, ROOT)} does not exist (the pre-registration lock has not been done)']
    try: R = json.load(open(lp))
    except Exception as e: return [f'lock file unreadable: {e!r}']
    if not os.path.exists(os.path.join(ROOT, CARD_FILE)):
        print(f'note: the rule card ({CARD_FILE}) is not part of this repository (only its sha256 is published, results/spike20/lock.json); lock comparison skipped'); return []
    if not all(k in R for k in ('commit', 'card_sha256', 'inputs_sha256', 'files')): return ['lock file lacks commit / card_sha256 / inputs_sha256 / files']
    err = []
    try: cur = current(R.get('card_head', card_head))
    except ValueError as e: return err + [str(e)]
    if cur['card_sha256'] != R['card_sha256']: err.append('card section hash differs from the lock file')
    ch = sorted(k for k in set(cur['files']) | set(R['files']) if cur['files'].get(k) != R['files'].get(k))
    if ch: err.append(f'{len(ch)} input file(s) differ from the lock file (changed / added / removed): {ch[:12]}{" ..." if len(ch) > 12 else ""}')
    if cur['inputs_sha256'] != R['inputs_sha256'] and not ch: err.append('input listing hash differs from the lock file')
    st = git('status', '--porcelain', '--', *INPUTS).strip()
    if st: err.append('input paths are not clean (uncommitted changes or untracked files):\n' + st)
    H = R['commit']
    if subprocess.run(['git', 'merge-base', '--is-ancestor', H, 'HEAD'], cwd=ROOT, capture_output=True).returncode != 0: err.append(f'locked commit {H} is not an ancestor of HEAD')
    else:
        changed = git('diff', '--name-only', H, 'HEAD', '--', *INPUTS).split()
        if changed: err.append(f'input files changed since the locked commit {H}: {changed[:12]}')
    return err
def write(out=None, card_head=CARD_HEAD, min_lines=60):
    out = out or os.path.join(ROOT, LOCK)
    if os.path.exists(out): raise SystemExit(f'refuse: {out} exists (a lock is never overwritten)')
    if len(card_text(card_head).splitlines()) < min_lines: raise SystemExit('refuse: the card section is suspiciously short (headings inside the card must be ### not ##)')
    c = current(card_head); os.makedirs(os.path.dirname(out), exist_ok=True); json.dump(c, open(out, 'w'), indent=1, sort_keys=True); return c
if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''; arg = lambda k: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else None
    if cmd == 'paths': print('\n'.join(INPUTS))
    elif cmd == 'write':
        o = arg('--out'); c = write(os.path.abspath(o) if o else None); print(f"lock written: commit {c['commit']} card {c['card_sha256']} inputs {c['inputs_sha256']} ({c['n_files']} files)")
    elif cmd == 'verify':
        lp = arg('--lock'); e = verify(os.path.abspath(lp) if lp else None); print('LOCK OK' if not e else 'LOCK FAILED:\n' + '\n'.join(e)); sys.exit(1 if e else 0)
    else: sys.exit(__doc__)
