"""Sparse CUDA forward with deterministic, reference-correct backward.

The released local grad_B CUDA kernels contain colliding non-atomic +=.
Keep their forward for exact inference compatibility; compute the VJP with
unique sparse scatter and batched GEMM. This intentionally changes buggy
training gradients and must be disclosed for historical comparisons.
"""
from contextlib import contextmanager
import torch
import smm_cuda
from torch.autograd.function import once_differentiable

class SMM_QmK(torch.autograd.Function):
 @staticmethod
 def forward(ctx,a,b,index):
  ctx.save_for_backward(a,b,index)
  return smm_cuda.SMM_QmK_forward_cuda(a.contiguous(),b.contiguous(),index.contiguous())
 @staticmethod
 @once_differentiable
 def backward(ctx,grad):
  a,b,index=ctx.saved_tensors
  # Every focused row contains distinct key IDs (top-k selection, no replacement).
  dense=grad.new_zeros(a.shape[0],a.shape[1],b.shape[2]).scatter(-1,index.long(),grad)
  return dense@b.transpose(-2,-1),a.transpose(-2,-1)@dense,None

class SMM_AmV(torch.autograd.Function):
 @staticmethod
 def forward(ctx,a,b,index):
  ctx.save_for_backward(a,b,index)
  return smm_cuda.SMM_AmV_forward_cuda(a.contiguous(),b.contiguous(),index.contiguous())
 @staticmethod
 @once_differentiable
 def backward(ctx,grad):
  a,b,index=ctx.saved_tensors
  dense=a.new_zeros(a.shape[0],a.shape[1],b.shape[1]).scatter(-1,index.long(),a)
  ga=(grad@b.transpose(-2,-1)).gather(-1,index.long())
  return ga,dense.transpose(-2,-1)@grad,None

@contextmanager
def safe_native_forward():
 """Scope native PFT dispatch to this single-threaded forward only.

 Autograd records the selected Function, so backward remains correct after
 restoring dispatch. Importing this module does not alter legacy models.
 """
 from . import pft_arch
 old_q,old_v=pft_arch.SMM_QmK,pft_arch.SMM_AmV
 pft_arch.SMM_QmK,pft_arch.SMM_AmV=SMM_QmK,SMM_AmV
 try:yield
 finally:pft_arch.SMM_QmK,pft_arch.SMM_AmV=old_q,old_v
