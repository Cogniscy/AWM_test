"""Known-answer tests for swapped commands, amplitude ambiguity and graph gates."""
import numpy as np
from move6_score import candidate_dist, retrieval, hit, upper, sign, MODES
from move6_cal import graph
from move6_panel import BRANCH


def run():
    assert (BRANCH[3:,0]==np.repeat(BRANCH[1:3,0],2)).all()
    assert (BRANCH[3:,1]==[-1,1,-1,1]).all()
    x = np.broadcast_to(np.eye(18).reshape(1,1,2,9,18),(48,2,2,9,18)).copy()
    info,mask,gap = graph(x,.5)
    assert gap.shape==(48,91) and mask.all()
    # Only the main graph can affect calibration.
    x[0,:,:,7:]=0
    x[1,0,1,6]=x[1,1,0,1]
    assert np.array_equal(np.flatnonzero(~graph(x,.5)[1]),[1])
    y = x[...,1:,:]
    # Undo the intentional collision for the exact retrieval test.
    y[1,0,1,5]=y[1,1,1,5]
    p = np.broadcast_to(y,(len(MODES),*y.shape)).copy()
    d = candidate_dist(p,y)
    assert retrieval(d).all()
    assert not any(retrieval(d,k).any() for k in (4,2,1))
    assert retrieval(candidate_dist(p[:,:,:,::-1],y),4).all()
    assert retrieval(candidate_dist(p[:,:,:,:,[1,0,4,5,2,3,7,6]],y),2).all()
    assert retrieval(candidate_dist(p[:,:,:,:,[0,1,3,2,5,4,6,7]],y),1).all()
    assert not retrieval(np.ones_like(d)).any()
    err = np.ones((48,2,2,8))
    err[0,1,0,0] = 1.01
    err[1,0,1,5] = 1.01
    err[...,6:] = 4
    first,end,both = hit(err)
    assert (first.sum(),end.sum(),both.sum())==(191,383,381)
    assert not both[0,0,:2].any() and both[0,0,2:].all()
    ok = np.ones(48,int)
    assert sign(ok,ok)["p"]==1 and sign(ok,1-ok)["p"]==2**-47
    np.testing.assert_allclose(upper(0,48),1-(.025/30)**(1/48))
    print("OK: 91 distinct pairs, cross-depth collisions, signed path swaps, prefix criterion and tails")


if __name__=="__main__":
    run()
