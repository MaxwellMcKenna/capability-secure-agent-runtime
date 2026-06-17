"""
Small pure-Python Ed25519 fallback used when no crypto dependency is present.

Source: adapted from the pyca/ed25519 pure-Python reference implementation
(`ed25519.py`, CC0-1.0), itself based on the original ed25519.cr.yp.to Python
implementation. A related Toy25519 version of that reference code credits
Mike Hamburg's 2015 updates. This module is intentionally isolated so it can be
replaced by cryptography/PyNaCl in production builds.

Warning: Python big-integer arithmetic is not constant-time. Use this fallback
for interoperability tests and dependency-free verification only.
"""
from __future__ import annotations

import hashlib


B = 256
Q = 2**255 - 19
L = 2**252 + 27742317777372353535851937790883648493


def _h(message: bytes) -> bytes:
    return hashlib.sha512(message).digest()


def _pow2(x: int, p: int) -> int:
    while p > 0:
        x = x * x % Q
        p -= 1
    return x


def _inv(z: int) -> int:
    z2 = z * z % Q
    z9 = _pow2(z2, 2) * z % Q
    z11 = z9 * z2 % Q
    z2_5_0 = z11 * z11 % Q * z9 % Q
    z2_10_0 = _pow2(z2_5_0, 5) * z2_5_0 % Q
    z2_20_0 = _pow2(z2_10_0, 10) * z2_10_0 % Q
    z2_40_0 = _pow2(z2_20_0, 20) * z2_20_0 % Q
    z2_50_0 = _pow2(z2_40_0, 10) * z2_10_0 % Q
    z2_100_0 = _pow2(z2_50_0, 50) * z2_50_0 % Q
    z2_200_0 = _pow2(z2_100_0, 100) * z2_100_0 % Q
    z2_250_0 = _pow2(z2_200_0, 50) * z2_50_0 % Q
    return _pow2(z2_250_0, 5) * z11 % Q


D = -121665 * _inv(121666) % Q
I = pow(2, (Q - 1) // 4, Q)


def _xrecover(y: int) -> int:
    xx = (y * y - 1) * _inv(D * y * y + 1) % Q
    x = pow(xx, (Q + 3) // 8, Q)
    if (x * x - xx) % Q != 0:
        x = x * I % Q
    if x % 2 != 0:
        x = Q - x
    return x


BY = 4 * _inv(5)
BX = _xrecover(BY)
BASE = (BX % Q, BY % Q, 1, BX * BY % Q)
IDENT = (0, 1, 1, 0)


def _edwards_add(p: tuple[int, int, int, int], q: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x1, y1, z1, t1 = p
    x2, y2, z2, t2 = q
    a = (y1 - x1) * (y2 - x2) % Q
    b = (y1 + x1) * (y2 + x2) % Q
    c = t1 * 2 * D * t2 % Q
    dd = z1 * 2 * z2 % Q
    e = b - a
    f = dd - c
    g = dd + c
    h = b + a
    return (e * f % Q, g * h % Q, f * g % Q, e * h % Q)


def _edwards_double(p: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x1, y1, z1, _t1 = p
    a = x1 * x1 % Q
    b = y1 * y1 % Q
    c = 2 * z1 * z1 % Q
    e = ((x1 + y1) * (x1 + y1) - a - b) % Q
    g = -a + b
    f = g - c
    h = -a - b
    return (e * f % Q, g * h % Q, f * g % Q, e * h % Q)


def _scalarmult(p: tuple[int, int, int, int], e: int) -> tuple[int, int, int, int]:
    if e == 0:
        return IDENT
    q = _scalarmult(p, e // 2)
    q = _edwards_double(q)
    if e & 1:
        q = _edwards_add(q, p)
    return q


def _encode_int(y: int) -> bytes:
    return y.to_bytes(32, "little")


def _encode_point(p: tuple[int, int, int, int]) -> bytes:
    x, y, z, _t = p
    zi = _inv(z)
    x = x * zi % Q
    y = y * zi % Q
    encoded = bytearray(y.to_bytes(32, "little"))
    encoded[31] |= (x & 1) << 7
    return bytes(encoded)


def _bit(h: bytes, i: int) -> int:
    return (h[i // 8] >> (i % 8)) & 1


def _hint(message: bytes) -> int:
    return int.from_bytes(_h(message), "little")


def _decode_int(s: bytes) -> int:
    return int.from_bytes(s, "little")


def _is_on_curve(p: tuple[int, int, int, int]) -> bool:
    x, y, z, t = p
    return (
        z % Q != 0
        and x * y % Q == z * t % Q
        and (y * y - x * x - z * z - D * t * t) % Q == 0
    )


def _decode_point(s: bytes) -> tuple[int, int, int, int]:
    if len(s) != 32:
        raise ValueError("point length is wrong")
    y = int.from_bytes(s, "little") & ((1 << 255) - 1)
    x = _xrecover(y)
    if x & 1 != _bit(s, B - 1):
        x = Q - x
    p = (x, y, 1, x * y % Q)
    if not _is_on_curve(p):
        raise ValueError("decoding point that is not on curve")
    return p


def public_key_from_seed(seed: bytes) -> bytes:
    """Return the 32-byte Ed25519 public key for a 32-byte private seed."""
    if len(seed) != 32:
        raise ValueError("Ed25519 private seed must be 32 bytes")
    h = _h(seed)
    a = 2 ** (B - 2) + sum(2**i * _bit(h, i) for i in range(3, B - 2))
    return _encode_point(_scalarmult(BASE, a))


def sign(message: bytes, seed: bytes) -> bytes:
    """Sign message with a 32-byte Ed25519 private seed."""
    public_key = public_key_from_seed(seed)
    h = _h(seed)
    a = 2 ** (B - 2) + sum(2**i * _bit(h, i) for i in range(3, B - 2))
    r = _hint(h[32:64] + message)
    encoded_r = _encode_point(_scalarmult(BASE, r))
    s = (r + _hint(encoded_r + public_key + message) * a) % L
    return encoded_r + _encode_int(s)


def verify(signature: bytes, message: bytes, public_key: bytes) -> bool:
    """Verify a 64-byte Ed25519 signature against a 32-byte public key."""
    if len(signature) != 64 or len(public_key) != 32:
        return False
    try:
        r = _decode_point(signature[:32])
        a = _decode_point(public_key)
    except ValueError:
        return False
    s = _decode_int(signature[32:64])
    if s >= L:
        return False
    h = _hint(_encode_point(r) + public_key + message)
    left = _scalarmult(BASE, s)
    right = _edwards_add(r, _scalarmult(a, h))
    x1, y1, z1, _t1 = left
    x2, y2, z2, _t2 = right
    return (x1 * z2 - x2 * z1) % Q == 0 and (y1 * z2 - y2 * z1) % Q == 0
