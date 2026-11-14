"""Export already rendered frames with actual drawer/base labels; no simulation."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import imageio.v2 as imageio
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('run',type=Path)
a=p.parse_args()
d=np.load(a.run/'trajectory.npz')
images=sorted((a.run/'frames').glob('*.png'))
if len(images)<2:raise RuntimeError('Too few frames')
out=a.run/'contact_rollout.mp4'
with imageio.get_writer(out,fps=2,codec='libx264',quality=7,macro_block_size=16) as writer:
 for path in images:
  k=int(path.stem)
  rgb=Image.open(path).convert('RGB').resize((512,512))
  panel=Image.new('RGB',(512,544),'white');panel.paste(rgb,(0,32))
  draw=ImageDraw.Draw(panel)
  base=float(np.linalg.norm(d['base'][k,:2,3]-d['base'][0,:2,3]))
  draw.text((6,6),f'{k/30:.2f}s | drawer {d["cabinet_q"][k,0]:.3f}m | base net {base:.3f}m',fill='black')
  writer.append_data(np.asarray(panel))
ids=np.linspace(0,len(images)-1,4,dtype=int)
panel=Image.new('RGB',(1024,284),'white');draw=ImageDraw.Draw(panel)
for j,index in enumerate(ids):
 path=images[index];k=int(path.stem)
 panel.paste(Image.open(path).convert('RGB').resize((256,256)),(j*256,28))
 draw.text((j*256+4,6),f'{k/30:.2f}s, q={d["cabinet_q"][k,0]:.3f}m',fill='black')
panel.save(a.run/'overview.jpg',quality=85)
print(out)
