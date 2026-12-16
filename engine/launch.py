"""Select a labeled JP-Extra dataset, train a new role and synthesize a preview."""
import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys

home=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',type=Path,nargs='?')
    p.add_argument('--steps',type=int,default=500)
    p.add_argument('--rank',type=int,default=4)
    p.add_argument('--style')
    args=p.parse_args()
    data=args.dataset
    if not data:
        import tkinter as tk
        from tkinter.filedialog import askdirectory
        dialog=tk.Tk()
        dialog.withdraw()
        path=askdirectory(title='选择含 esd.list 和 raw 的标注目录',initialdir=home/'datasets',parent=dialog)
        dialog.destroy()
        if not path:return
        data=Path(path)
    data=data.resolve()
    if not (data/'esd.list').is_file() or not (data/'raw').is_dir():
        p.error('请选择标注器导出的数据集目录，需要 esd.list 和 raw。')
    folder=home/'voices'/(data.name+datetime.now().strftime('_%Y%m%d_%H%M%S'))
    print('输出目录',folder,flush=True)
    cmd=[sys.executable,'-u',str(home/'engine/role.py'),str(data),str(folder),
         '--steps',str(args.steps),'--rank',str(args.rank)]
    if args.style:cmd+=['--style',args.style]
    subprocess.run(cmd,check=True)
    subprocess.run([str(home/'runtime/speak.exe'),str(folder/'voice.safetensors'),
                    'おかえりなさい。今日はどんな一日でしたか？',str(folder/'sample.wav')],check=True)
    print('完成，角色权重和试听位于',folder)

if __name__=='__main__':main()
