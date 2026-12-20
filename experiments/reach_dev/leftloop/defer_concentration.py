"""Single stopping rule, concentration of stable alternatives at the deadline."""
import numpy as np

def support(alt,kind):
    mass=alt.sum(-1).clip(0,1)
    safe=mass.clip(min=1e-12)
    dom=alt[...,0]
    sq=(alt**2).sum(-1)
    if kind=='mass':return mass
    if kind=='dominant':return dom
    if kind=='l2':return np.sqrt(sq)
    if kind=='collision':return sq/safe
    if kind=='topcollision':return dom**2/safe
    if kind=='excess':return np.maximum(2*dom-mass,0)
    raise KeyError(kind)

def variants(raw,stats):
    # Shape [prompt, time, draw, feature]. No branch outcomes enter here.
    eligible=(stats[:,2,:,1]>0)&(stats[:,2,:,2]==0)
    alt=stats[:,2,:,42:]
    for kind in ('mass','dominant','l2','collision','topcollision','excess'):
        signal=support(alt,kind).clip(0,1)
        for power in (1,2,3,4,6,8):
            late=.9*(1-(1-signal)**power)*eligible
            for early in (1.,.5,0.):
                q=raw.copy()
                q[:,:2]*=early
                q[:,2]=late
                yield (kind,power,early),q
    # Second round. Increase contrast around the neutral point of the late score.
    for kind,power in [('mass',1),('dominant',3),('dominant',4),('l2',2),('l2',3),('collision',4),('collision',6)]:
        p=1-(1-support(alt,kind).clip(0,1))**power
        for beta in [2,4,8,np.inf]:
            s=(p>=.5).astype(float) if np.isinf(beta) else p**beta/(p**beta+(1-p)**beta)
            for early in [1.,.5,0.]:
                q=raw.copy()
                q[:,:2]*=early
                q[:,2]=.9*s*eligible
                yield (kind+'^'+str(beta),power,early),q
