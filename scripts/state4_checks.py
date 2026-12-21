"""Protocol checks runnable in the AWM training environment without held audio."""
import numpy as np
import torch
from state4_fit import TRAINED, S, step, training_pairs, initialize, gates
from state4_score import errors, upper, mcnemar


def run():
    # Verify the exact tail inversion on extreme and complementary counts.
    np.testing.assert_allclose(upper(0,48),1-(.05/224)**(1/48))
    assert upper(24,48)<.75<upper(25,48) and 1-upper(3,48)<.75<1-upper(2,48)
    one = np.ones(48,bool)
    assert mcnemar(one,one)==(0,0,1.,1.)
    assert mcnemar(one,~one)[2]==2**-47
    # Coincident wrong ends and mutually inconsistent close ends fail for different reasons.
    x = np.zeros((1,48,2,4,3))
    y = np.zeros((4,48,2,3))
    x[:,0,0,2:,0] = 2.
    x[:,1,0,2:,0] = [.8,-.8]
    x[:,2,0,2:,0] = [1.,0.]
    hit = (errors(x,y,1.)[...,2:]<=1).all((-1,-2))
    np.testing.assert_array_equal(hit[0,:3],[False,False,True])
    # Three supervision levels differ only in the late block. Full target changes
    # cannot affect input formation or labels for the partial and narrow models.
    from state4_fit import vectors
    v = vectors("train","contentvec","iu")
    t,features,labels = training_pairs(v,"iu")
    _,changed,answers = training_pairs(dict(v,AB2=-v["AB2"],BA2=-v["BA2"]),"iu")
    assert torch.equal(features,changed)
    for i,k in enumerate(TRAINED):
        index = i*S
        assert torch.equal(labels[index,:72],labels[0,:72])
        assert torch.equal(answers[index],labels[index])==(k not in ("D6","D6Q","D6J"))
        if k in ("D4","D6Q"):
            assert not features[index,:,:768].any()
        if k not in ("D4","D5","D6Q","D3"):
            assert not features[index,:,768:-2].any()
    # Check that action A cannot use the parameters reserved for B in J.
    params = initialize()
    j = TRAINED.index("J")*S
    out = step(params,features[:,:36],gates())
    out[j,:,0].sum().backward()
    assert params[2].grad[j,:64].abs().sum()>0 and not params[2].grad[j,64:].any()
    print("OK: binomial and paired thresholds, joint criterion, data isolation, action gates")


if __name__=="__main__":
    run()
