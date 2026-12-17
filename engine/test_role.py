"""Regression check using a trained role. No write access to the original role needed."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import subprocess
import wave
import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file,load_file
from role import runtime,read_labels

def check(path):
    with safe_open(str(path),framework='pt') as f:
        info=f.metadata()
    weights=load_file(str(path))
    with TemporaryDirectory(prefix='jp-role-') as d:
        folder=Path(d)
        def render(name,voice,error=None):
            out=folder/(name+'.wav')
            r=subprocess.run([runtime/'speak.exe',voice,'おかえり。',out,'54321'],capture_output=True,timeout=60)
            if error:
                assert r.returncode!=0 and not out.exists() and error in r.stderr,r.stderr
                return
            assert not r.returncode,r.stderr
            with wave.open(str(out),'rb') as wav:
                assert wav.getnchannels()==1 and wav.getframerate()==44100 and wav.getsampwidth()==2
                values=np.frombuffer(wav.readframes(wav.getnframes()),'<i2')
                assert len(values)>4410 and values.std()>50
                return values
        broken=folder/'broken.safetensors'
        for key in ('index', 'vocab', 'model'):
            save_file(weights,str(broken),metadata={**info,key:'0'*64})
            render('mismatch-'+key,broken,b'do not match')
        save_file({**weights,'speaker':weights['speaker'][:-1]},str(broken),metadata=info)
        render('shape',broken,b'tensor shape')
        a=render('trained',path)
        for key,v in weights.items():
            if key.endswith('.B'):v.zero_()
        zero=folder/'关闭增量.safetensors'
        save_file(weights,str(zero),metadata=info)
        b=render('baseline',zero)
        assert not np.array_equal(a,b)
        for invalid in ['../outside.wav|X|JP|おはよう','abc.wav|X|ZH|你好','oops']:
            (folder/'esd.list').write_text(invalid,encoding='utf8')
            try:read_labels(folder)
            except ValueError:pass
            else:raise AssertionError(invalid)
        print('PASS: wrong base, malformed speaker, WAV, LoRA ablation, dataset validation')

if __name__=='__main__':check(Path(sys.argv[1]).resolve())
