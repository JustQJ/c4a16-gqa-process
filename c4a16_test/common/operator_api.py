"""Validate AOT artifacts and prepare the public C4A16 operator call."""

import hashlib
import os
from pathlib import Path

import torch

from .mxfp4_schedule import canonical_metadata, summarize_metadata
from .perf_convert import to_npu_nd
from .perf_inputs import fill_device_cache
from .quant_flash_attn_golden import query_tensor

KERNELS = ("mixed_quant_flash_attn", "mixed_quant_flash_attn_metadata")


class Runtime:
    def __init__(self, alias_dir, device_id):
        from flashinfer.ascendc import load_contract
        from flashinfer.jit.discovery import AotPackageIndex
        from flashinfer.operators.testing import vendor_directory, vendor_search_path

        index = AotPackageIndex(roots=os.environ["FLASHINFER_AOT_PATHS"].split(os.pathsep))
        vendors = []
        fingerprints = {}
        manifests = {}
        for name in KERNELS:
            descriptor, _, spec = load_contract(f"ascendc/attention/{name}/native/Ascend950")
            package = index.find(spec, descriptor=descriptor, target_soc="Ascend950")
            vendors.append(vendor_directory(package, alias_dir))
            fingerprints[name] = spec.fingerprint
            manifests[name] = hashlib.sha256((package.directory / "manifest.json").read_bytes()).hexdigest()
        os.environ["ASCEND_CUSTOM_OPP_PATH"] = vendor_search_path(vendors, replace={Path(p).name for p in vendors})

        import torch_npu
        import flashinfer

        from .perf_device_check import check_device

        check_device(device_id)
        self.device = torch.device("npu", device_id)
        self.flashinfer = flashinfer
        self.mask = None
        adapter = Path(os.environ["FLASHINFER_ACLNN_ADAPTER_PATH"]) / "manifest.json"
        self.provenance = dict(
            backend="ascendc", package_file=str(flashinfer.__file__), device_id=device_id,
            visible_devices=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
            device_name=torch.npu.get_device_name(device_id), torch=str(torch.__version__),
            torch_npu=str(torch_npu.__version__), packages=fingerprints, package_manifests=manifests,
            adapter_manifest=hashlib.sha256(adapter.read_bytes()).hexdigest(),
            cann_home=os.environ.get("ASCEND_HOME_PATH"),
        )

    def make_metadata(self, case):
        cu = torch.tensor(case.cu_q, dtype=torch.int32, device=self.device)
        used_kv = torch.tensor(case.used_kv, dtype=torch.int32, device=self.device)
        used_q = (None if case.used_q is None
                  else torch.tensor(case.used_q, dtype=torch.int32, device=self.device))
        metadata = self.flashinfer.mixed_quant_flash_attn_metadata(
            case.heads, case.kv_heads, case.dim, cu, used_kv,
            seqused_q=used_q, max_seqlen_q=case.max_q, max_seqlen_kv=case.max_kv,
            mask_mode=case.mask, layout_kv=case.kv_layout,
            bn_split_mode=case.bn_split_mode, backend="ascendc",
        )
        return metadata, cu, used_kv, used_q

    def fetch_metadata(self, case):
        metadata, *_ = self.make_metadata(case)
        return canonical_metadata(metadata.cpu().flatten(), case)

    def inputs(self, case, profile):
        q = to_npu_nd(query_tensor(case), self.device)
        cache, table = fill_device_cache(case, profile, self.device)
        return q, cache, table

    def prepare(self, case, profile, *, inputs=None):
        q, cache, table = self.inputs(case, profile) if inputs is None else inputs
        metadata, cu, used_kv, used_q = self.make_metadata(case)
        summary = summarize_metadata(metadata[0, :16].cpu().tolist(), case)
        if case.mask == 3 and self.mask is None:
            self.mask = torch.ones((2048, 2048), dtype=torch.int8, device=self.device).triu_(1)
        output = (
            torch.empty_like(q),
            torch.empty((case.heads, q.shape[0]) if case.lse else (0,), dtype=torch.float32, device=self.device),
        )
        opts = dict(
            block_table=table, cu_seqlens_q=cu, seqused_kv=used_kv, seqused_q=used_q,
            attn_mask=self.mask if case.mask == 3 else None, mask_mode=case.mask,
            max_seqlen_q=case.max_q, max_seqlen_kv=case.max_kv, metadata=metadata,
            softmax_scale=case.scale, layout_kv=case.kv_layout, return_softmax_lse=case.lse,
            out=output, backend="ascendc",
        )

        def call():
            result = self.flashinfer.mixed_quant_flash_attn(q, *cache, **opts)
            if any(a is not b for a, b in zip(result, output)):
                raise AssertionError("Operator did not return the caller's output buffers")

        return call, output, summary
