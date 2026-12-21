"""Boundary checks for trajectory scoring, controls and prefix errors."""
import numpy as np
from path5_cal import gaps
from path5_score import identify, outcomes, sign, upper, summarize, MODES


def run():
    x = np.broadcast_to(np.eye(14).reshape(1,1,2,7,14),(48,2,2,7,14)).copy()
    gap,a,b = gaps(x)
    assert gap.shape==(48,91) and (gap>1).all()
    # Collision across unequal depths and different noise replicas.
    x[0,1,0,6] = x[0,0,1,0]
    assert (gaps(x)[0].min(1)==0).sum()==1
    # Values at tau pass. A bad first step loses both descendants at that noise.
    err = np.ones((48,2,2,6))
    err[0,1,0,0] = 1.01
    err[1,0,1,5] = 1.01
    first,end,both = outcomes(err)
    assert (first.sum(),end.sum(),both.sum())==(191,383,381)
    assert not both[0,0,:2].any() and both[0,0,2:].all()
    y = x[...,1:,:]
    pred = np.broadcast_to(y,(len(MODES),*y.shape)).copy()
    assert identify(pred,y).all()
    assert not identify(pred[:,:,:,::-1],y).any()
    assert not identify(np.zeros_like(pred),y).any()
    ok = np.ones(48,int)
    assert sign(ok,ok)["p"]==1 and sign(ok,1-ok)["p"]==2**-47
    np.testing.assert_allclose(upper(0,48),1-(.025/27)**(1/48))
    print("OK: 91 pairs, cross-depth collision, all prefix and noise gates, retrieval, exact tests")


if __name__=="__main__":
    run()
