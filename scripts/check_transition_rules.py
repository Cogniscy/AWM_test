"""Independently replay all pilot forecasts on CPU and verify published joint scores."""
import csv
import numpy as np
from transition_rules import RUN, OUT, SIZES, SEEDS, NAMES, MODES, PAIRS, blocks, inputs

i,c,_,_ = blocks("qualification")
features = inputs("qualification","sources",i)
saved = dict(np.load(RUN/"forecasts.npz"))
with (RUN/"tables/by_seed.csv").open() as source:
    scores = {(r['route'],int(r['blocks']),int(r['seed']),r['input'],r['mode']):float(r['joint'])
              for r in csv.DictReader(source)}
assert len(scores)==840
prev = {}
worst = 0
for k,size in enumerate(SIZES):
    archive = np.load(OUT/f"weights_{size}.npz")
    params = [archive[f"p{n}"].astype(float) for n in range(4)]
    for s,seed in enumerate(SEEDS):
        ids = set(archive[f"ids_{seed}"])
        assert prev.get(seed,set()) < ids and len(ids)==3*size
        prev[seed] = ids
        for j,name in enumerate(NAMES):
            z = (features[j].reshape(288,-1)-archive[f"{seed}_{name}_center"])@archive[f"{seed}_{name}_project"]
            for m,mode in enumerate(MODES):
                w,b,r,t = [a[s*21+j*7+m] for a in params]
                def move(x,axis,amount):
                    command = np.zeros((288,2))
                    command[:,axis] = amount
                    design = np.c_[x,np.eye(3)[c.repeat(2)],command,abs(command)]
                    effect = (np.tanh(design@w+b)@r+t)[:,33*axis:33*(axis+1)]*amount
                    return x+effect[:,:32],effect[:,32]*100
                for route,(a,l) in enumerate(PAIRS):
                    tag = ["seen","held"][route]
                    za,da = move(z,0,a/8)
                    zb,db = move(z,1,l/12)
                    pred = np.c_[da,db,da+move(za,1,l/12)[1],db+move(zb,0,a/8)[1]]
                    ref = saved["predictions"][k,s,j,m,route].reshape(288,4)
                    worst = max(worst,np.max(abs(pred-ref)))
                    goal = saved[tag][:,2].repeat(2)
                    good = np.ptp(np.c_[goal,ref[:,2:]],axis=1)<=15
                    assert abs(good.mean()*100-scores[tag,3*size,seed,name,mode])<1e-8
assert worst < .002, worst
print("420 CPU replays, 840 joint scores verified. Max forecast difference in Hz:",worst)
