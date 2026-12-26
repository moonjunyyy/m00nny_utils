"""Ed25519 signatures checked (RFC 8032, 5.1.7) with the standard library alone — for the site's sign-in tokens,
which its SSO signs with an Ed25519 key (system/channel.py).

Only verification is here. No secret key is handled, and what is checked (a public key, a message and its
signature) is public, so nothing needs to run in constant time. Points are kept in extended coordinates
(X, Y, Z, T), x = X/Z, y = Y/Z, xy = T/Z, with the addition and doubling of RFC 8032 5.1.4. A signature is
accepted when [8][S]B = [8]R + [8][k]A (the group equation of 5.1.7), with S < L and both points decoded as 5.1.3
decodes them.
"""
import base64
import hashlib
from functools import lru_cache

P = 2 ** 255 - 19
L = 2 ** 252 + 27742317777372353535851937790883648493  # the order of the base point
D = -121665 * pow(121666, P - 2, P) % P
SQRT_M1 = pow(2, (P - 1) // 4, P)
IDENTITY = (0, 1, 1, 0)

# SubjectPublicKeyInfo of an Ed25519 key (RFC 8410), before its 32 bytes
SPKI_PREFIX = bytes.fromhex("302a300506032b6570032100")


def _add(a, b):
    x1, y1, z1, t1 = a
    x2, y2, z2, t2 = b
    A = (y1 - x1) * (y2 - x2) % P
    B = (y1 + x1) * (y2 + x2) % P
    C = 2 * D * t1 * t2 % P
    Z = 2 * z1 * z2 % P
    E, F, G, H = B - A, Z - C, Z + C, B + A
    return E * F % P, G * H % P, F * G % P, E * H % P


def _double(a):
    x1, y1, z1, _ = a
    A = x1 * x1 % P
    B = y1 * y1 % P
    C = 2 * z1 * z1 % P
    H = A + B
    E = H - (x1 + y1) * (x1 + y1)
    G = A - B
    F = C + G
    return E * F % P, G * H % P, F * G % P, E * H % P


def _multiply(s: int, a):
    q = IDENTITY
    for bit in bin(s)[2:]:
        q = _double(q)
        if bit == "1":
            q = _add(q, a)
    return q


def _equal(a, b) -> bool:
    return (a[0] * b[2] - b[0] * a[2]) % P == 0 and (a[1] * b[2] - b[1] * a[2]) % P == 0


def _decode(s: bytes):
    """The point of a 32-byte encoding, None when it encodes none (5.1.3: y < p, x recovered, x = 0 with the sign
    bit set refused)."""
    if len(s) != 32:
        return None
    y = int.from_bytes(s, "little")
    sign, y = y >> 255, y & ((1 << 255) - 1)
    if y >= P:
        return None
    u, v = (y * y - 1) % P, (D * y * y + 1) % P
    x = u * pow(v, 3, P) * pow(u * pow(v, 7, P), (P - 5) // 8, P) % P
    vxx = v * x * x % P
    if vxx == (-u) % P and vxx != u:
        x = x * SQRT_M1 % P
    elif vxx != u:
        return None
    if x == 0 and sign:
        return None
    if x & 1 != sign:
        x = P - x
    return x, y, 1, x * y % P


BASE = _decode((4 * pow(5, P - 2, P) % P).to_bytes(32, "little"))


def verify(public_key: bytes, message: bytes, signature: bytes) -> bool:
    """Whether the signature (64 bytes) is the public key's (32 bytes) over the message. The answer for the same
    three is kept (the site's tokens come again within their minute)."""
    if len(public_key) != 32 or len(signature) != 64:
        return False
    return _verify(bytes(public_key), bytes(message), bytes(signature))


@lru_cache(maxsize=4096)
def _verify(public_key: bytes, message: bytes, signature: bytes) -> bool:
    a, r = _decode(public_key), _decode(signature[:32])
    if a is None or r is None:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= L:
        return False
    k = int.from_bytes(hashlib.sha512(signature[:32] + public_key + message).digest(), "little") % L
    left, right = _multiply(s, BASE), _add(r, _multiply(k, a))
    for _ in range(3):
        left, right = _double(left), _double(right)
    return _equal(left, right)


def public_key_from_pem(pem: bytes) -> bytes:
    """The 32 bytes of an Ed25519 public key in PEM (SubjectPublicKeyInfo, "-----BEGIN PUBLIC KEY-----"), as the
    site's SSO writes its sso-public.pem."""
    lines = [line.strip() for line in pem.strip().splitlines()]
    if not lines or lines[0] != b"-----BEGIN PUBLIC KEY-----" or lines[-1] != b"-----END PUBLIC KEY-----":
        raise ValueError("not a PEM public key")
    der = base64.b64decode(b"".join(lines[1:-1]), validate=True)
    if len(der) != len(SPKI_PREFIX) + 32 or not der.startswith(SPKI_PREFIX):
        raise ValueError("not an Ed25519 public key")
    return der[len(SPKI_PREFIX):]
