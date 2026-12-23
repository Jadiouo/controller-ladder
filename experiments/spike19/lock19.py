"""spike19 pre-specification lock. The result depends on more than spike19/*.py: the pipeline modules, the arena engine, the tuned R0 configuration, the frozen nets and the calibration constants.
LOCK PROCEDURE (done by hand by the author before the formal run; never by this code):
  1. finish the card, paste it into docs/03_hypotheses.md as section '## v11 ...' (to the end of the file), run tune/calib (already done), commit everything listed by `lock19.py paths` in ONE commit -> hash H.
  2. `lock19.py print` -> paste the printed block into results/spike19/README.md section 0 (commit H, card sha256, inputs sha256, per-file sha256); commit README (only README may change after H).
  3. run19.py new calls `lock19.py verify` as its first step: H must be an ancestor of HEAD; NO input path may differ between H and HEAD (other commits and the deviation table in results/spike19/README.md are allowed);
     the working tree of every input path must be clean; the card section (from '## v11' up to the next '## ' heading or the end of the file) and the input listing must hash to the README values. Any mismatch: refuse to run.
  The deviation table lives in results/spike19/README.md (not hashed), never in the card text.
In this repository the rule card and the README of results/spike19 are not included: verify() then prints a note and skips the comparison.
usage: lock19.py paths | print | verify"""
import os, sys, subprocess, hashlib, re
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); os.chdir(ROOT)
CARD_FILE = 'docs/03_hypotheses.md'; CARD_HEAD = '## v11'; README = 'results/spike19/README.md'
INPUTS = ['spike09a', 'spike09b', 'spike10a', 'spike10b', 'spike11a', 'spike13b', 'spike14a', 'spike15c', 'spike15d', 'spike19', 'arena', 'results/spike10b', 'results/spike15c/models', 'results/spike17a/calib.json',
          'results/spike19/calib.json', 'results/spike19/tune_full_dt4.json', 'requirements-lock.txt', 'pyproject.toml']          # the card is covered by its own section hash (CARD_FILE is not an input path: other sections of the file may change)
def git(*a): return subprocess.run(['git', *a], capture_output=True, text=True, cwd=ROOT).stdout
def card_text():
    t = open(os.path.join(ROOT, CARD_FILE), encoding='utf-8').read(); i = 0 if t.startswith(CARD_HEAD) else t.find('\n' + CARD_HEAD) + 1
    if i <= 0 and not t.startswith(CARD_HEAD): raise SystemExit(f'no "{CARD_HEAD}" section in {CARD_FILE}')
    j = t.find('\n## ', i + 1)                      # the section ends at the next level-2 heading (a later section such as ## v12 does not change the card hash) or at the end of the file
    return (t[i:] if j < 0 else t[i:j]).rstrip('\n') + '\n'          # trailing blank lines are not part of the card
def listing(): return git('ls-files', '-s', '--', *INPUTS)
def current():
    L = listing(); return dict(commit=git('rev-parse', 'HEAD').strip(), card_sha256=hashlib.sha256(card_text().encode('utf-8')).hexdigest(), inputs_sha256=hashlib.sha256(L.encode()).hexdigest(), n_files=len(L.splitlines()))
def parse_readme():
    t = open(os.path.join(ROOT, README), encoding='utf-8').read(); g = lambda k: (re.search(rf'^{k}:\s*`?([0-9a-f]{{7,64}})`?\s*$', t, re.M) or [None, None])[1]
    return dict(commit=g('lock_commit'), card_sha256=g('lock_card_sha256'), inputs_sha256=g('lock_inputs_sha256'))
def verify():
    if not os.path.exists(os.path.join(ROOT, CARD_FILE)):
        print(f'note: the rule card ({CARD_FILE}) is not part of this repository (only its sha256 is published, results/spike19/lock.json); lock comparison skipped'); return []
    err = []; cur = current(); st = git('status', '--porcelain', '--', *[p for p in INPUTS]).strip()
    if st: err.append('input paths are not clean:\n' + st)
    if not os.path.exists(os.path.join(ROOT, README)): return err + [f'{README} does not exist (lock not done)']
    R = parse_readme()
    if not all(R.values()): return err + [f'{README} lacks lock_commit / lock_card_sha256 / lock_inputs_sha256 lines']
    H = R['commit']
    if subprocess.run(['git', 'merge-base', '--is-ancestor', H, 'HEAD'], cwd=ROOT).returncode != 0: err.append(f'locked commit {H} is not an ancestor of HEAD')
    else:
        changed = git('diff', '--name-only', H, 'HEAD', '--', *INPUTS).split()
        if changed: err.append(f'input files changed since the locked commit {H}: {changed}')
    if cur['card_sha256'] != R['card_sha256']: err.append('card section hash differs from README')
    if cur['inputs_sha256'] != R['inputs_sha256']: err.append('input listing hash differs from README')
    return err
if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'paths': print('\n'.join(INPUTS))
    elif cmd == 'print':
        c = current(); print(f"lock_commit: {c['commit']}\nlock_card_sha256: {c['card_sha256']}\nlock_inputs_sha256: {c['inputs_sha256']}\nlock_n_files: {c['n_files']}\n\nper-file (git ls-files -s):\n{listing()}")
    elif cmd == 'verify':
        e = verify(); print('LOCK OK' if not e else 'LOCK FAILED:\n' + '\n'.join(e)); sys.exit(1 if e else 0)
    else: sys.exit(__doc__)
