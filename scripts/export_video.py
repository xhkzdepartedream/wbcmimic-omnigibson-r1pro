"""Export actual captured frames at their recorded cadence, without changing aspect ratio.

New replay runs use video_capture.json. Legacy runs infer the cadence from
frame indices at the original 30 Hz control period; sparse old recordings
remain sparse rather than being accelerated or interpolated.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import imageio.v2 as imageio



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    a=p.parse_args()
    d=np.load(a.run/'trajectory.npz')
    images=sorted((a.run/'frames').glob('*.png'))
    if len(images)<2: raise RuntimeError('Too few frames')
    indices=np.array([int(path.stem) for path in images])
    metadata=a.run/'video_capture.json'
    if metadata.exists():
        capture=json.loads(metadata.read_text())
        dt=float(capture['control_dt']); stride=int(capture['frame_stride'])
    else:
        dt=1/30
        steps,counts=np.unique(np.diff(indices),return_counts=True)
        stride=int(steps[np.argmax(counts)])
    if dt<=0 or stride<=0: raise ValueError('Invalid capture cadence')
    if np.any(np.diff(indices[:-1])!=stride) or not 0<indices[-1]-indices[-2]<=stride:
        raise ValueError('Captured frame indices have missing or irregular intervals')
    if indices[0]!=0 or indices[-1]>=len(d['base']):
        raise ValueError('Captured frames do not match trajectory state indices')
    fps=1/(dt*stride)
    out=a.run/'contact_rollout.mp4'
    with Image.open(images[0]) as first: width,height=first.size
    header=32
    with imageio.get_writer(out,fps=fps,codec='libx264',quality=8,macro_block_size=16) as writer:
        for path,k in zip(images,indices):
            rgb=Image.open(path).convert('RGB')
            if rgb.size!=(width,height): raise ValueError('Image dimensions changed during capture')
            panel=Image.new('RGB',(width,height+header),'white');panel.paste(rgb,(0,header))
            draw=ImageDraw.Draw(panel)
            base=float(np.linalg.norm(d['base'][k,:2,3]-d['base'][0,:2,3]))
            draw.text((8,8),f'{k*dt:.2f}s | drawer {d["cabinet_q"][k,0]:.3f}m | base net {base:.3f}m',fill='black')
            writer.append_data(np.asarray(panel))
    thumb_width=256; thumb_height=round(height*thumb_width/width)
    ids=np.linspace(0,len(images)-1,4,dtype=int)
    panel=Image.new('RGB',(4*thumb_width,thumb_height+28),'white');draw=ImageDraw.Draw(panel)
    for j,index in enumerate(ids):
        k=indices[index]
        panel.paste(Image.open(images[index]).convert('RGB').resize((thumb_width,thumb_height)),(j*thumb_width,28))
        draw.text((j*thumb_width+4,6),f'{k*dt:.2f}s, q={d["cabinet_q"][k,0]:.3f}m',fill='black')
    panel.save(a.run/'overview.jpg',quality=90)
    info=dict(path=str(out),fps=fps,frame_count=len(images),width=width,height=height+header,
              control_dt=dt,frame_stride=stride,first_state=int(indices[0]),last_state=int(indices[-1]),
              simulated_duration_s=float((indices[-1]-indices[0])*dt),encoded_duration_s=len(images)/fps)
    (a.run/'video_export.json').write_text(json.dumps(info,indent=2))
    print(json.dumps(info),flush=True)


if __name__ == '__main__':
    main()
