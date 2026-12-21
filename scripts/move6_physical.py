"""Independent JD2 transfer-function measurements for both orders of the signed movements."""
import sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import move6_panel as panel
from move6_panel import RUN, check_lock, initialize, states, table
from move6_cal import blocks, commands


def block(record):
    v = panel.vtl
    poses = states(record,"test")
    out = np.empty((2,9,3))
    for k,i in np.ndindex(2,9):
        q = poses[k,i]
        area = min(v.tube(q)["areas_cm2"])
        try:
            r,s = [v.resonance(q,2,n) for n in (4096,8192)]
        except ValueError:
            r,s = np.nan,np.nan
        out[k,i] = [r,s,area]
    return out


def main(replay):
    path = RUN/"distances/physical.npz"
    if not replay:
        check_lock()
        with ProcessPoolExecutor(5,initializer=initialize) as pool:
            result = np.stack(list(pool.map(block,blocks("source"))))
        path.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(path,measures=result,cmd=commands("source"))
    with np.load(path) as pack:
        res,c = pack["measures"],pack["cmd"]
    f = np.where(abs(res[...,0]-res[...,1])<=1,res[...,0],np.nan)
    assert np.min(res[...,2])>.04
    rows = []
    for i in range(len(f)):
        a,b = c[i]
        for j in range(4):
            path = (2*(j//2)-1)*a+(2*(j%2)-1)*b
            start = f[i,:,0]
            mid = f[i,:,1+j//2]
            end = f[i,:,3+j]
            d = end-start
            delta = d[1]-d[0]
            rows.append(dict(block=i,path=j,first=panel.AXES[a.argmax()],second=panel.AXES[b.argmax()],
               **dict(zip(panel.AXES,path*panel.PERCENT)),start0=start[0],start1=start[1],
               mid0=mid[0],mid1=mid[1],end0=end[0],end1=end[1],shift0=d[0],shift1=d[1],
               gap=abs(delta),valid=int(np.isfinite(delta)),different=int(abs(delta)>30),
               opposite=int(d[0]*d[1]<0),min_area=np.min(res[i,...,2])))
    table("physical",rows)
    print("Physical pairs",len(rows),sum(r["valid"] for r in rows),sum(r["different"] for r in rows),
          sum(r["opposite"] for r in rows),np.nanmedian([r["gap"] for r in rows]))


if __name__=="__main__":
    main("--replay" in sys.argv)
