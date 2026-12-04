"""Frozen group-INT8 and coarse-shortlist recipes, inference only."""
import math
import torch
import triton
import triton.language as tl
from torch.nn import functional as F
from .exact_scorer import ExactCachedScorer
from .pipeline_graph import PipelineGraph,query_state_capture

RECIPES = {'coarse25': dict(group=0, fraction=.25)}


@triton.jit
def read_bank(B,S,v,frame,d,valid,G:tl.constexpr):
    x=tl.load(B+(v*288+frame)*768+d,mask=valid,other=0)
    if G>0:
        scale=tl.load(S+(v*288+frame)*(768//G)+d//G,mask=valid,other=0)
        x=(x.to(tl.float32)*scale.to(tl.float32)).to(tl.float16)
    return x


@triton.jit
def score_kernel(Q,B,S,IDs,Out,NC:tl.constexpr,G:tl.constexpr,INDEXED:tl.constexpr):
    j=tl.program_id(0);query=tl.program_id(1)
    if INDEXED:v=tl.load(IDs+query*NC+j)
    else:v=j
    row=tl.arange(0,16);kk=tl.arange(0,64);frame=tl.arange(0,128)
    af=tl.zeros((16,128),tl.float32);al=tl.zeros((16,128),tl.float32);ac=tl.zeros((16,128),tl.float32)
    for step in range(12):
        d=step*64+kk
        x=tl.load(Q+(query*8+row[:,None])*768+d[None,:],mask=row[:,None]<5,other=0)
        f=read_bank(B,S,v,frame[None,:],d[:,None],frame[None,:]<128,G)
        l=read_bank(B,S,v,128+frame[None,:],d[:,None],frame[None,:]<128,G)
        c=read_bank(B,S,v,256+frame[None,:],d[:,None],frame[None,:]<32,G)
        af+=tl.dot(x,f,allow_tf32=False)
        al+=tl.dot(x,l,allow_tf32=False)
        ac+=tl.dot(x,c,allow_tf32=False)
    ac=tl.where(frame[None,:]<32,ac,-float('inf'))
    fine=tl.sum(tl.where(row==0,tl.max(af,1),0.),0)
    local=tl.sum(tl.where((row>0)&(row<5),tl.max(al,1),0.),0)/4.
    coarse=tl.sum(tl.where(row==0,tl.max(ac,1),0.),0)
    score=.5*(.75*fine+.25*local)+.5*coarse
    tl.store(Out+query*NC+j,score)


@triton.jit
def coarse_kernel(Q,C,Out,NV:tl.constexpr):
    v=tl.program_id(0);query=tl.program_id(1)
    row=tl.arange(0,16);kk=tl.arange(0,64);frame=tl.arange(0,128)
    acc=tl.zeros((16,128),tl.float32)
    for step in range(12):
        d=step*64+kk
        x=tl.load(Q+(query*8+row[:,None])*768+d[None,:],mask=row[:,None]<5,other=0)
        z=tl.load(C+(v*32+frame[None,:])*768+d[:,None],mask=frame[None,:]<32,other=0)
        acc+=tl.dot(x,z,allow_tf32=False)
    acc=tl.where(frame[None,:]<32,acc,-float('inf'))
    score=tl.sum(tl.where(row==0,tl.max(acc,1),0.),0)
    tl.store(Out+query*NV+v,score)


@torch.no_grad()
def quantize(bank,group):
    x=bank.float().reshape(len(bank),288,768//group,group)
    scale=(x.abs().amax(-1)/127).clamp_min(1e-7).half()
    code=(x/scale.float()[...,None]).round().clamp(-127,127).to(torch.int8)
    return code.reshape(len(bank),288,768).contiguous(),scale.contiguous()


def pack_query(q,slots):
    q=F.normalize(q,dim=-1).half();s=F.normalize(slots,dim=-1).half()
    return torch.cat((q[:,None],s,torch.zeros_like(s[:,:3])),1).contiguous()


class CompressedScorer(ExactCachedScorer):
    def __init__(self,exact,bank,scales,coarse,recipe):
        self.model=exact.model;self.device=exact.device;self.slot_count=4
        self.video_count=exact.video_count;self.recipe=recipe
        cfg=RECIPES[recipe];self.group=cfg['group']
        self.count=self.video_count if cfg['fraction'] is None else min(self.video_count,max(128,math.ceil(self.video_count*cfg['fraction'])))
        self.indexed=cfg['fraction'] is not None
        self.bank=bank;self.scales=scales;self.coarse=coarse

    @torch.no_grad()
    def __call__(self,q,slots):
        packed=pack_query(q,slots)
        if self.indexed:
            proxy=torch.empty((len(q),self.video_count),device=q.device,dtype=torch.float32)
            coarse_kernel[(self.video_count,len(q))](packed,self.coarse,proxy,self.video_count,num_warps=4,num_stages=2)
            ids=proxy.argsort(dim=1,descending=True,stable=True)[:,:self.count].contiguous()
        else:ids=packed
        scores=torch.empty((len(q),self.count),device=q.device,dtype=torch.float32)
        score_kernel[(self.count,len(q))](packed,self.bank,self.scales,ids,scores,self.count,self.group,self.indexed,num_warps=4,num_stages=2)
        if self.indexed:
            full=torch.full((len(q),self.video_count),-torch.inf,device=q.device,dtype=torch.float32)
            return full.scatter_(1,ids,scores)
        return scores


class CompressedPipeline(PipelineGraph):
    def _compute(self,raw):
        _,q,s=query_state_capture(self.model,raw)
        scores=self.scorer(q,s)
        return scores,scores.argsort(dim=1,descending=True,stable=True)


@torch.no_grad()
def kernel_check():
    checks=[]
    for negative in (False,True):
        packed=F.normalize(torch.randn(3,8,768,device='cuda'),dim=-1).half()
        half=F.normalize(torch.randn(7,288,768,device='cuda'),dim=-1).half()
        if negative:packed=-packed.abs();half=half.abs()
        for group in (0,16,64):
            if group:bank,scales=quantize(half,group);decoded=(bank.float().reshape(7,288,768//group,group)*scales.float()[...,None]).reshape(7,288,768).half().float()
            else:bank=half;scales=half;decoded=half.float()
            q=packed.float()
            f=torch.einsum('qd,vtd->qvt',q[:,0],decoded[:,:128]).max(-1).values
            l=torch.einsum('qkd,vtd->qkvt',q[:,1:5],decoded[:,128:256]).max(-1).values.mean(1)
            c=torch.einsum('qd,vtd->qvt',q[:,0],decoded[:,256:]).max(-1).values
            expected=.5*(.75*f+.25*l)+.5*c
            ids=torch.tensor([[6,1,3],[4,0,5],[2,6,1]],device='cuda')
            for indexed in (False,True):
                count=3 if indexed else 7
                out=torch.empty((3,count),device='cuda')
                score_kernel[(count,3)](packed,bank,scales,ids,out,count,group,indexed,num_warps=4,num_stages=2)
                target=expected.gather(1,ids) if indexed else expected
                torch.testing.assert_close(out,target,atol=2e-5,rtol=0)
                checks.append(float((out-target).abs().max()))
        coarse=half[:,256:].contiguous();out=torch.empty(3,7,device='cuda')
        coarse_kernel[(7,3)](packed,coarse,out,7,num_warps=4,num_stages=2)
        expected=torch.einsum('qd,vtd->qvt',packed[:,0].float(),coarse.float()).max(-1).values
        torch.testing.assert_close(out,expected,atol=2e-5,rtol=0)
        checks.append(float((out-expected).abs().max()))
    return dict(status='passed',cases=len(checks),max_abs_error=max(checks),tests='All-negative similarities; odd query count; nontrivial candidate indices; INT8 groups 16/64 and FP16; coarse proxy')
