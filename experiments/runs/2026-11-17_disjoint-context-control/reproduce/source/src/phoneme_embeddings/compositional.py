"""Shared residual action operator; terminal supervision supplied by the trainer."""
import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self,width,bottleneck):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(width,bottleneck),nn.GELU(),nn.Linear(bottleneck,width))

    def forward(self,x):return x+self.net(x)


class SharedPredictor(nn.Module):
    def __init__(self,dimension,actions,width=64,depth=2,bottleneck=None,conditional=True):
        super().__init__()
        if min(dimension,actions,width)<1 or depth<0:raise ValueError('Invalid architecture')
        self.actions=actions;self.conditional=conditional
        self.input=nn.Linear(dimension+actions,width)
        self.blocks=nn.ModuleList([ResidualBlock(width,bottleneck or width) for _ in range(depth)])
        self.output=nn.Linear(width,dimension)

    def step(self,z,action):
        code=torch.nn.functional.one_hot(action,self.actions).to(dtype=z.dtype)
        if not self.conditional:code=torch.zeros_like(code)
        h=torch.nn.functional.gelu(self.input(torch.cat([z,code],dim=-1)))
        for block in self.blocks:h=block(h)
        return z+self.output(h)

    def forward(self,z,actions,return_states=False):
        states=[]
        for index in range(actions.shape[1]):
            z=self.step(z,actions[:,index]);states.append(z)
        return (z,states) if return_states else z


class PhonemeReadout(nn.Module):
    def __init__(self,dimension,classes,width=128):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(dimension,width),nn.GELU(),nn.Linear(width,classes))

    def forward(self,x):return self.net(x)
