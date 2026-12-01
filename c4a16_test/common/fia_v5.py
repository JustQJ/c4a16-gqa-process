"""Call the original ACLNN FIA V5 paged FP4 path on existing NPU tensors."""

from contextlib import ExitStack, contextmanager
import ctypes as ct
import hashlib
import os
from pathlib import Path

import torch


ACL_INT8, ACL_INT32, ACL_BF16 = 2, 3, 27
ACL_FLOAT8_E8M0, ACL_FLOAT4_E2M1 = 37, 40
ACL_FORMAT_ND = 2
_Handle = ct.c_void_p
_Dims = ct.POINTER(ct.c_int64)
_Size = ct.c_uint64


def _bind(library, name, result, *args):
    function = getattr(library, name)
    function.restype = result
    function.argtypes = args
    return function


def _array(values):
    return (ct.c_int64 * len(values))(*values)


class FiaV5:
    def __init__(self):
        libdir = Path(os.environ["ASCEND_HOME_PATH"]) / "lib64"
        op_api = Path(os.environ.get("C4A16_FIA_V5_LIBRARY", libdir / "libopapi.so")).resolve(strict=True)
        aclnn = ct.CDLL(str(op_api))
        metadata = ct.CDLL(str(libdir / "libnnopbase.so"))
        acl = ct.CDLL(str(libdir / "libascendcl.so"))
        self._tensor = _bind(metadata, "aclCreateTensor", _Handle, _Dims, _Size, ct.c_int, _Dims,
                             ct.c_int64, ct.c_int, _Dims, _Size, _Handle)
        self._tensor_list = _bind(metadata, "aclCreateTensorList", _Handle, ct.POINTER(_Handle), _Size)
        self._int_array = _bind(metadata, "aclCreateIntArray", _Handle, _Dims, _Size)
        self._destroy_tensor = _bind(metadata, "aclDestroyTensor", ct.c_int, _Handle)
        self._destroy_tensor_list = _bind(metadata, "aclDestroyTensorList", ct.c_int, _Handle)
        self._destroy_int_array = _bind(metadata, "aclDestroyIntArray", ct.c_int, _Handle)
        self._last_error = _bind(acl, "aclGetRecentErrMsg", ct.c_char_p)
        i = ct.c_int64
        self._workspace = _bind(
            aclnn, "aclnnFusedInferAttentionScoreV5GetWorkspaceSize", ct.c_int,
            *([_Handle] * 31), i, ct.c_double, i, i, ct.c_char_p, i,
            i, i, i, i, ct.c_bool, i, i, i, i, _Handle, _Handle, ct.POINTER(_Size), ct.POINTER(_Handle),
        )
        self._launch = _bind(aclnn, "aclnnFusedInferAttentionScoreV5", ct.c_int,
                             _Handle, _Size, _Handle, _Handle)
        with op_api.open("rb") as library:
            self.provenance = dict(library=str(op_api), sha256=hashlib.file_digest(library, "sha256").hexdigest())

    def _check(self, status, operation):
        if status != 0:
            detail = (self._last_error() or b"").decode(errors="replace")
            raise RuntimeError(f"{operation} failed ({status}) {detail}")

    def _descriptor(self, tensor, dtype, *, packed=False):
        if not tensor.is_contiguous():
            raise ValueError("FIA V5 comparison requires contiguous tensors")
        shape, strides = list(tensor.shape), list(tensor.stride())
        if packed:
            shape[-1] *= 2
            strides[:-1] = [stride * 2 for stride in strides[:-1]]
        dims = _array(shape)
        descriptor = self._tensor(dims, len(shape), dtype, _array(strides), 0, ACL_FORMAT_ND,
                                  dims, len(shape), tensor.data_ptr())
        if not descriptor:
            raise RuntimeError("aclCreateTensor failed for FIA V5")
        return descriptor

    @contextmanager
    def prepare(self, case, inputs, mask, output):
        physical_q = tuple(b - a for a, b in zip(case.cu_q, case.cu_q[1:]))
        if (case.kv_layout != "PA_BNBD" or case.scale_dtype != "e8m0"
                or case.q_lengths != physical_q or case.lse):
            raise ValueError("FIA V5 comparison expects BNBD/E8M0, unpadded TND and LSE disabled")
        # A single bottom-right causal query can see every valid KV token.
        sparse_mode = 0 if max(physical_q) == 1 else case.mask
        q, (k, v, ks, vs), table = inputs
        pages = table.clamp_min(0).reshape(-1).long()
        batch, slots = table.shape

        def logical_scale(scale):
            gathered = scale.view(torch.uint8).index_select(0, pages)
            gathered = gathered.reshape(batch, slots, case.kv_heads, case.page, case.dim // 32)
            # The signed byte view preserves the E8M0 bits. 127 is unit scale.
            gathered.view(torch.int8).masked_fill_(table.lt(0)[..., None, None, None], 127)
            return gathered.transpose(1, 2).reshape(1, batch, case.kv_heads, slots * case.page, case.dim // 32)

        ks, vs = logical_scale(ks), logical_scale(vs)
        torch.npu.synchronize(q.device)
        with ExitStack() as cleanup:
            def tensor(arg, dtype):
                desc = self._descriptor(arg, dtype)
                cleanup.callback(self._destroy_tensor, desc)
                return desc

            def tensor_list(arg):
                desc = self._descriptor(arg, ACL_FLOAT4_E2M1, packed=True)
                result = self._tensor_list((_Handle * 1)(desc), 1)
                if not result:
                    self._destroy_tensor(desc)
                    raise RuntimeError("aclCreateTensorList failed for FIA V5")
                # The tensor list owns its member descriptor.
                cleanup.callback(self._destroy_tensor_list, result)
                return result

            def lengths(values):
                result = self._int_array(_array(values), len(values))
                if not result:
                    raise RuntimeError("aclCreateIntArray failed for FIA V5")
                cleanup.callback(self._destroy_int_array, result)
                return result

            args = (
                tensor(q, ACL_BF16), tensor_list(k), tensor_list(v), None,
                tensor(mask, ACL_INT8) if sparse_mode == 3 else None,
                lengths(case.cu_q[1:]), lengths(case.used_kv), None,
                None, None, None, None, None, None, tensor(table, ACL_INT32), None, None,
                tensor(ks, ACL_FLOAT8_E8M0), None, tensor(vs, ACL_FLOAT8_E8M0), None,
                None, None, None, None, None, None, None, None, None, None,
                case.heads, case.scale, 2147483647, 2147483647, b"TND", case.kv_heads, sparse_mode,
                1, case.page, 0, False, 6, 6, 0, 0, tensor(output, ACL_BF16), None,
            )
            workspaces = []

            def launch():
                stream = torch.npu.current_stream(q.device)
                size, executor = _Size(), _Handle()
                self._check(self._workspace(*args, ct.byref(size), ct.byref(executor)),
                            "aclnnFusedInferAttentionScoreV5GetWorkspaceSize")
                # Keep old allocations alive if capture requires a larger workspace.
                if size.value and (not workspaces or workspaces[-1].numel() < size.value):
                    workspaces.append(torch.empty(size.value, dtype=torch.uint8, device=q.device))
                self._check(self._launch(workspaces[-1].data_ptr() if size.value else None,
                                         size, executor, stream.npu_stream), "aclnnFusedInferAttentionScoreV5")

            try:
                yield launch
            finally:
                torch.npu.synchronize(q.device)

    def run(self, case, inputs, mask, output):
        with self.prepare(case, inputs, mask, output) as launch:
            launch()
