"""Decode BN1 and BN2/S1G SectionStreamK records produced by C4A16 metadata."""

from collections import defaultdict


RECORD_WORDS = 16


def summarize_metadata(header, case):
    q_tile = 16 if case.max_q == 1 else 32
    kv_tile = 256 if case.dim == 256 else 512
    if len(header) != RECORD_WORDS:
        raise ValueError("Truncated C4A16 metadata header")
    sections, has_fd, m, n, aic, aiv, grouped = header[:7]
    if (sections < 1 or aic < 1 or aiv != 2 * aic or has_fd not in (0, 1)
            or grouped != int(case.bn_split_mode == 0) or header[15] not in (0, 1)
            or (m, n) != (q_tile, kv_tile)):
        raise ValueError(f"Invalid C4A16 metadata: {header}")
    return dict(grouped=bool(grouped), q_tile=m, kv_tile=n, sections=sections,
                aic=aic, aiv=aiv, flashdecode=bool(has_fd), need_init_output=bool(header[15]))


def schedule_words(metadata, summary):
    used = RECORD_WORDS * (1 + summary["sections"] * (summary["aic"] + summary["aiv"]))
    if used > len(metadata):
        raise ValueError("Truncated C4A16 schedule")
    return used


def canonical_metadata(metadata, case):
    """Keep the initialized schedule prefix for the cache key."""
    summary = summarize_metadata(metadata[:RECORD_WORDS].tolist(), case)
    return metadata[:schedule_words(metadata, summary)].clone()


def decode_sections(metadata, case):
    meta = metadata.tolist()
    summary = summarize_metadata(meta[:RECORD_WORDS], case)
    schedule_words(meta, summary)
    m_base, n_base, aic, aiv = (summary[key] for key in ("q_tile", "kv_tile", "aic", "aiv"))
    group_size = case.heads // case.kv_heads if summary["grouped"] else 1
    batch_count, task_heads = len(case.used_kv), case.heads // group_size
    batch_heads = batch_count * task_heads
    fd_base = RECORD_WORDS * (1 + summary["sections"] * aic)
    ranges = {}
    for batch, (q_len, kv_len) in enumerate(zip(case.q_lengths, case.used_kv)):
        query_rows = q_len * group_size
        for m, row in enumerate(range(0, query_rows, m_base)):
            last_q = (min(row + m_base, query_rows) - 1) // group_size + 1
            end = max(0, last_q + kv_len - q_len) if case.mask == 3 else kv_len
            ranges[batch, m] = end

    segments, fd_records = defaultdict(list), defaultdict(list)
    for section in range(summary["sections"]):
        fa_start = RECORD_WORDS * (1 + section * aic)
        for offset in range(fa_start, fa_start + RECORD_WORDS * aic, RECORD_WORDS):
            bn0, m0, s0, bn1, m1, s1, slot = meta[offset:offset+7]
            if not 0 <= bn0 <= bn1 <= batch_heads or min(m0, s0, m1, s1, slot) < 0:
                raise ValueError("Invalid C4A16 FA task range")
            for bn in range(bn0, min(bn1 + 1, batch_heads)):
                batch = bn // task_heads
                count = (case.q_lengths[batch] * group_size + m_base - 1) // m_base
                first = m0 if bn == bn0 else 0
                last = min(count, m1 + bool(s1)) if bn == bn1 else count
                for m in range(first, last):
                    start = s0 * n_base if (bn, m) == (bn0, m0) else 0
                    limit = ranges[batch, m]
                    end = min(limit, s1*n_base) if (bn, m) == (bn1, m1) and s1 else limit
                    if start < end:
                        segments[bn, m].append((start, end))
        fd_start = fd_base + RECORD_WORDS * section * aiv
        for offset in range(fd_start, fd_start + RECORD_WORDS * aiv, RECORD_WORDS):
            bn, m, workspace, splits, row, rows = meta[offset:offset+6]
            if rows == 0:
                continue
            if not 0 <= bn < batch_heads or (bn // task_heads, m) not in ranges or splits < 2 \
                    or not 0 <= workspace <= 2*aic-splits or not 0 <= row < row+rows <= m_base:
                raise ValueError("Invalid C4A16 FD task record")
            fd_records[bn, m].append(splits)

    if bool(fd_records) != summary["flashdecode"]:
        raise ValueError("C4A16 FD flag disagrees with the section table")
    result = defaultdict(list)
    for (batch, m), end in ranges.items():
        if not end:
            continue
        row_start = m * m_base
        row_stop = min(row_start + m_base, case.q_lengths[batch] * group_size)
        for head in range(task_heads):
            key = (batch * task_heads + head, m)
            parts = segments[key]
            cursor = 0
            for start, stop in parts:
                if start != cursor:
                    raise ValueError(f"Discontinuous C4A16 KV range for {key}")
                cursor = stop
            if (cursor != end or any(value != len(parts) for value in fd_records.get(key, ()))
                    or (len(parts) > 1) != (key in fd_records)):
                raise ValueError(f"Incomplete C4A16 FA/FD coverage for {key}: {parts}")
            # A grouped tile can start or end partway through a token's group of Q heads.
            for head_in_group in range(group_size):
                q_start = (row_start + group_size - 1 - head_in_group) // group_size
                q_stop = (row_stop + group_size - 1 - head_in_group) // group_size
                if q_start < q_stop:
                    q_head = head * group_size + head_in_group
                    result[batch].append((q_head, q_start, q_stop, tuple(parts)))
    return result
