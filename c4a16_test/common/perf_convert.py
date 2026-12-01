"""Physical ND transfer and storage reinterpretation for packed E2M1 operands."""

import torch


def to_npu_nd(tensor, device):
    return tensor.contiguous().reshape(-1).to(device).reshape(tensor.shape)


def fp4_storage(raw):
    if raw.dtype != torch.uint8:
        raise ValueError("Packed E2M1 storage must be uint8")
    return raw.view(torch.float4_e2m1fn_x2)


def kv_storage_view(tensor, layout, *, scale):
    """View canonical [P,Hkv,S,width] bytes or scales in the public cache layout."""
    if layout == "PA_BBND":
        return tensor.transpose(1, 2)
    if layout == "PA_NZ":
        if scale:
            return tensor.transpose(2, 3)
        return tensor.unflatten(-1, (tensor.shape[-1] // 8, 8)).transpose(2, 3)
    return tensor
