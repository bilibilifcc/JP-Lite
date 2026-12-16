from pathlib import Path
import numpy as np, subprocess, os, time
here=Path(__file__).resolve().parent
lab=Path(os.environ.get('JP_LAB',here.parent/'cache')).resolve()
install=Path(os.getenv("VOICE_HOME",here.parents[1]/'LyricsScreen/lyrics-p4/dist/ex-pet-native-win-x64')).resolve()
(lab/'data').mkdir(parents=True,exist_ok=True)
orig=install/'voice'
vocab={s:i for i,s in enumerate((orig/'vocab.txt').read_text(encoding='utf8').splitlines())}
index={s:tuple(map(int,d)) for line in (orig/'index.txt').read_text().splitlines() for s,*d in [line.split()]}
def arr(s):
 o,a,i,k=index[s]
 return np.memmap(orig/'model.bin','<f2' if k else '<f4',mode='r',offset=o,shape=(a*i*max(1,k),))
def front(t):
 p=subprocess.run([install/'bin/frontend.exe'],cwd=orig,input=t.encode(),capture_output=True,timeout=12)
 if p.returncode: raise RuntimeError(p.stderr.decode(errors='replace'))
 return p.stdout
cases=['おかえり。','もう、無理しないで。','ねえ、今日はどんな一日だった？','あら、まだ起きていたの。','その本なら、昨日図書館で借りたばかりよ。','雨がやんだら、二人で散歩に行きませんか。','やった！本当に完成したんだね！','別に、あなたのことなんて心配してないわよ。','画面の右上にある設定ボタンを押してみて。','少し寂しかったけれど、また会えて嬉しい。','コーヒーとミルクティー、どちらがいい？','鍵を忘れちゃったみたい。どうしよう。','先輩、締め切りは明日の午後三時ですよ。','走って、走って、やっと電車に間に合った。','大丈夫。うまくいかない日だってあるわ。焦らず、一つずつ片付けていきましょう。','今夜は風が心地いいから、帰りに少しだけ遠回りして、川沿いの小さな公園まで歩いてみない？','えっ、本当ですか？','お兄ちゃん、ちょっと待って！','あしたの朝、七時半に起こしてね。','図書委員会の仕事が終わったら、駅前の喫茶店で待ち合わせましょう。']
if __name__=='__main__':
 print(len(vocab))
 for i,t in enumerate(cases):
  b=front(t);(lab/f'data/u{i:02}.txt').write_bytes(b)
  print(t,''.join(list(vocab)[int(k)] for k in b.splitlines()[1].split()))
