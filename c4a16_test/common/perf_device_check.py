"""Check that the selected Ascend device and required FP4 dtype are available."""

import argparse

import torch


def check_device(device_id):
    import torch_npu  # noqa: F401
    if not torch.npu.is_available() or not 0 <= device_id < torch.npu.device_count():
        raise RuntimeError(f"NPU {device_id} is unavailable")
    if not hasattr(torch, "float4_e2m1fn_x2"):
        raise RuntimeError("The active PyTorch does not expose E2M1 packed dtype")
    torch.npu.set_device(device_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-id", type=int, default=0)
    args = parser.parse_args()
    check_device(args.device_id)
    print(torch.npu.get_device_name(args.device_id))


if __name__ == "__main__":
    main()
