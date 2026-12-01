"""FIA BF16 Attention and FP32 LSE acceptance rules."""

import torch

ATTENTION_RULE = "fia-bf16-v1"
ATTENTION_TOLERANCES = (1e-4, 0.0078125)
LSE_TOLERANCES = (2.5e-5, 0.005)
FIA_MAX_MISMATCH_FRACTION = 0.005
FIA_NORMALIZATION_FLOOR = 2 ** -14 / 0.005
FIA_MAX_NORMALIZED_ERROR = 10.0


def check_outputs(case, outputs):
    out, lse = outputs
    expected = (case.cu_q[-1], case.heads, case.dim)
    if out.dtype != torch.bfloat16 or out.shape != expected or not torch.isfinite(out).all():
        raise AssertionError(f"Attention must be finite BF16 with shape {expected}")
    expected_lse = (case.heads, expected[0]) if case.lse else (0,)
    if lse.dtype != torch.float32 or lse.shape != expected_lse or torch.isnan(lse).any() or torch.isneginf(lse).any():
        raise AssertionError(f"LSE must be FP32 with shape {expected_lse}, finite or +inf")


def _compare(actual, expected, atol, rtol, *, fia_bf16=False):
    if not torch.equal(torch.isposinf(actual), torch.isposinf(expected)):
        raise AssertionError("Empty-row +inf locations differ")
    maximum = relative = normalized_mismatch = 0.
    mismatched = finite_count = 0
    flat, ref = actual.reshape(-1), expected.reshape(-1)
    for act, exp in zip(flat.split(1 << 20), ref.split(1 << 20)):
        valid = torch.isfinite(exp)
        if not valid.any():
            continue
        act, exp = act[valid].float(), exp[valid].float()
        err = (act - exp).abs()
        maximum = max(maximum, err.max().item())
        relative = max(relative, (err / exp.abs().clamp_min(atol)).max().item())
        outside = err > atol + rtol * exp.abs()
        count = int(outside.sum())
        mismatched += count
        if fia_bf16 and count:
            # Match FIA tiny RDV's additional check on elements outside isclose.
            denom = torch.maximum(act[outside].abs(), exp[outside].abs()).clamp_min(FIA_NORMALIZATION_FLOOR)
            normalized_mismatch = max(normalized_mismatch, (err[outside] / (denom + 2e-9)).max().item())
        finite_count += err.numel()
    metrics = dict(max_abs=maximum, max_rel_with_floor=relative, finite_elements=finite_count,
                   mismatched=mismatched, atol=atol, rtol=rtol, passed=mismatched == 0)
    if fia_bf16:
        pass_fraction = 1 - mismatched / finite_count if finite_count else 1.
        metrics.update(
            rule=ATTENTION_RULE, pass_fraction=pass_fraction,
            required_pass_fraction=1 - FIA_MAX_MISMATCH_FRACTION,
            max_normalized_mismatch=normalized_mismatch, max_normalized_error_limit=FIA_MAX_NORMALIZED_ERROR,
            passed=(mismatched <= finite_count * FIA_MAX_MISMATCH_FRACTION
                    and normalized_mismatch < FIA_MAX_NORMALIZED_ERROR),
        )
    return metrics


def compare_attention(actual, expected):
    if actual.shape != expected.shape or actual.dtype != torch.bfloat16 or expected.dtype != torch.bfloat16:
        raise AssertionError("Expected BF16 Attention of matching shape")
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise AssertionError("Attention must be finite")
    return _compare(actual, expected, *ATTENTION_TOLERANCES, fia_bf16=True)


def compare(case, reference, outputs):
    check_outputs(case, reference)
    check_outputs(case, outputs)
    boundaries = case.cu_q
    for b, (q_len, kv_len) in enumerate(zip(case.q_lengths, case.used_kv)):
        prefix = q_len if not kv_len else max(0, q_len - kv_len) if case.mask == 3 else 0
        for rows in (slice(boundaries[b], boundaries[b] + prefix),
                     slice(boundaries[b] + q_len, boundaries[b + 1])):
            if torch.count_nonzero(outputs[0][rows]).item():
                raise AssertionError("Attention contains nonzero values on empty rows")
    result = {"attention": compare_attention(outputs[0], reference[0])}
    if case.lse:
        result["lse"] = _compare(outputs[1], reference[1], *LSE_TOLERANCES)
    return result


