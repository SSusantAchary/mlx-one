"""Conservative benchmark eligibility; no production registration or fallback change."""


def verifier_supported(m, k, n, bits, group, dtype, *, split_k=False):
    if bits not in (4, 8) or group not in (32, 64, 128) or dtype not in ("float16", "bfloat16"):
        return False
    # The public entry points are specifically four- and six-row algorithms.
    # Five pads to six upstream, but this campaign requests 1/2/4/6/8 explicitly.
    if m not in (4, 6) or k <= 0 or k % group or k % 64 or n <= 0:
        return False
    return n % (4 if split_k else (32 if m == 4 else 16)) == 0


def omlx_supported(m, k, n, bits, group, dtype, variant):
    tiles = {0: (32, 32), 4: (64, 64), 8: (32, 64)}  # BK, BN
    if variant not in tiles or bits not in (4, 8) or group not in (64, 128):
        return False
    if dtype not in ("float16", "bfloat16") or m <= 0 or k <= 0 or n <= 0:
        return False
    bk, bn = tiles[variant]
    return k % group == 0 and k % bk == 0 and n % bn == 0
