"""Train the text bridge once against the frozen JP-Extra G_0 projection."""
import hashlib
import os
from pathlib import Path

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for buf in iter(lambda: f.read(1048576), b''):
            h.update(buf)
    return h.hexdigest()

def initial():
    return Path(os.environ.get('SBV2_ROOT', Path(__file__).resolve().parents[2]/'Style-Bert-VITS2')).resolve()/'pretrained_jp_extra/G_0.safetensors'

if __name__ == '__main__':
    import argparse
    from safetensors import safe_open
    from prep import main
    from train import fit
    from base import lab, cases, front
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--examples', type=int, default=57344)
    parser.add_argument('--epochs', type=int, default=12)
    args = parser.parse_args()
    for i, line in enumerate(cases):
        (lab/f'data/u{i:02}.txt').write_bytes(front(line))
    with safe_open(str(initial()), framework='pt', device='cpu') as f:
        projection = {key: f.get_tensor(key) for key in ('enc_p.bert_proj.weight','enc_p.bert_proj.bias')}
    main(args.examples, 7, projection)
    fit(7, args.epochs, base_id=sha(initial()))
