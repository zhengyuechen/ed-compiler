"""A paired disorder difference requires identical base draws and starting streams."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile

ft = Path(__file__).resolve().parents[1] / 'bench' / 'ftlm'
with tempfile.TemporaryDirectory() as folder:
    d = Path(folder)
    prefix = str(d/'pair')
    result = d/'out.json'
    def draw(sigma, i, *options):
        f = d/f'pair_s{sigma}_r{i:02d}.jsonl'
        subprocess.run([sys.executable, str(ft/'thermo_run.py'), 'triangular', '3,0,0,3', '1',
                        '--device', 'cpu', '--dense', '5', '--NL', '20', '--R', '0:4',
                        '--disorder', str(sigma), '--draw', str(i), '--out', str(f), *options],
                       check=True)
        return f

    def post(failure=None):
        p = subprocess.run([sys.executable, str(ft/'disorder_post.py'), str(result),
                            prefix, '--T', '0.3:2:4', '--h', '0.2'], capture_output=True, text=True)
        if failure:
            assert p.returncode and failure in p.stderr, p.stderr
        else:
            assert not p.returncode, p.stderr
            row = json.loads(result.read_text())
            assert len(row['runs']) == 4 and row['paired']['0.2-0.1']['n'] == 2

    for sigma in (0.1, 0.2):
        draw(sigma, 0)
        f = draw(sigma, 1)
    post()
    original = result.read_bytes()
    f.rename(d/'pair_s0.2_r02.jsonl')
    post('mislabeled')
    (d/'pair_s0.2_r02.jsonl').rename(d/'keep')
    draw(0.2, 1, '--seed', '9')
    post('unpaired')
    assert result.read_bytes() == original
print('test_thermo_pairing: ok')
