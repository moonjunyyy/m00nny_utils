"""Encrypted, authenticated channels between the site's servers — the inference server and any other: TLS with
the internal CA's certificates on both ends, the calling service named by the Kerberos principal in its
certificate, and the user a request is for named by the site's sign-in or by a service allowed to act for users.

Three layers, each its own:
 - the channel: TLS 1.2 or later, both ends presenting certificates of the internal CA (server_context,
   client_context); a peer without one is refused at the handshake.
 - the caller: the principal in the peer certificate's subjectAltName, an otherName of type id-pkinit-san
   (1.3.6.1.5.2.2) holding a KRB5PrincipalName (RFC 4556 3.2.2), read as NAME/instance@REALM (peer_principal) —
   the identity the KDC knows the service by; the certificate only proves it on the channel.
 - the user: the site's sign-in token in X-Auth-Token — the JWT the SSO signs with its Ed25519 key (EdDSA; sub the
   uid, aud the backend, a minute long), checked with the public key only, as the site's backends check it; or
   X-Acting-For: <uid> from a caller principal the server allows to act for users; or an API key (Authorization:
   Bearer) whose SHA-256 is in the server's keys file, for OpenAI-style clients (Authenticator).

Client speaks JSON and server-sent events over the same channel, for the apps that call a server.

Only the standard library is used: the certificate is read from its DER (the handshake has already checked it
against the CA), and the token's EdDSA signature is checked by system/ed25519.py.
"""
import base64
import binascii
import hashlib
import http.client
import json
import re
import ssl
import time
from pathlib import Path
from typing import Iterator, NamedTuple, Optional
from urllib.parse import urlsplit

from . import ed25519

KRB5_PRINCIPAL_OID = "1.3.6.1.5.2.2"  # id-pkinit-san
SAN_OID = "2.5.29.17"                 # subjectAltName
NT_PRINCIPAL = 1
LEEWAY = 5  # seconds of clock skew tolerated, as the site's backends do
UID = re.compile(r"[A-Za-z0-9._@-]{1,64}")


# ── KRB5PrincipalName (DER) ──

def _tlv(tag: int, content: bytes) -> bytes:
    n = len(content)
    if n < 0x80:
        length = bytes([n])
    else:
        raw = n.to_bytes((n.bit_length() + 7) // 8, "big")
        length = bytes([0x80 | len(raw)]) + raw
    return bytes([tag]) + length + content


def _read(der: bytes, at: int = 0):
    # (tag, content, the index after it); ValueError when the bytes are not a whole DER element there
    if at + 2 > len(der):
        raise ValueError("truncated DER")
    tag, n = der[at], der[at + 1]
    at += 2
    if n & 0x80:
        k = n & 0x7F
        if k == 0 or k > 4 or at + k > len(der):
            raise ValueError("a DER length that is not definite")
        n = int.from_bytes(der[at:at + k], "big")
        at += k
    if at + n > len(der):
        raise ValueError("truncated DER")
    return tag, der[at:at + n], at + n


def _items(der: bytes):
    # (tag, content) of each element of a constructed value's content
    at = 0
    while at < len(der):
        tag, content, at = _read(der, at)
        yield tag, content


def _oid(dotted: str) -> bytes:
    # the content octets of an OBJECT IDENTIFIER
    arcs = [int(a) for a in dotted.split(".")]
    out = bytearray([40 * arcs[0] + arcs[1]])
    for arc in arcs[2:]:
        chunk = [arc & 0x7F]
        arc >>= 7
        while arc:
            chunk.append(0x80 | (arc & 0x7F))
            arc >>= 7
        out += bytes(reversed(chunk))
    return bytes(out)


def encode_principal(principal: str, name_type: int = NT_PRINCIPAL) -> bytes:
    """The DER of the KRB5PrincipalName of NAME/instance@REALM (an otherName value of id-pkinit-san)."""
    name, _, realm = principal.rpartition("@")
    if not name or not realm:
        raise ValueError(f"{principal!r}: a principal is NAME[/instance]@REALM")
    parts = b"".join(_tlv(0x1B, c.encode()) for c in name.split("/"))
    pname = _tlv(0x30, _tlv(0xA0, _tlv(0x02, bytes([name_type]))) + _tlv(0xA1, _tlv(0x30, parts)))
    return _tlv(0x30, _tlv(0xA0, _tlv(0x1B, realm.encode())) + _tlv(0xA1, pname))


def decode_principal(der: bytes) -> str:
    """NAME/instance@REALM from the DER of a KRB5PrincipalName (or of it inside its [0] wrapper)."""
    tag, body, _ = _read(der)
    if tag == 0xA0:  # the otherName value's explicit wrapper
        tag, body, _ = _read(body)
    if tag != 0x30:
        raise ValueError("not a KRB5PrincipalName")
    _, realm_t, at = _read(body)
    _, realm, _ = _read(realm_t)
    _, pname_t, _ = _read(body, at)
    _, pname, _ = _read(pname_t)
    _, _, at = _read(pname)          # [0] name-type
    _, strings_t, _ = _read(pname, at)
    _, strings, _ = _read(strings_t)
    parts, at = [], 0
    while at < len(strings):
        _, s, at = _read(strings, at)
        parts.append(s.decode())
    return "/".join(parts) + "@" + realm.decode()


# ── the channel ──

def server_context(cert: str, key: str, ca: str, client_certs: str = "required") -> ssl.SSLContext:
    """TLS for a server: its certificate and key, the internal CA for the clients' certificates ("required", or
    "optional": a client without one gets no principal)."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(cert, key)
    ctx.load_verify_locations(ca)
    ctx.verify_mode = {"required": ssl.CERT_REQUIRED, "optional": ssl.CERT_OPTIONAL}[client_certs]
    return ctx


def client_context(ca: str, cert: Optional[str] = None, key: Optional[str] = None) -> ssl.SSLContext:
    """TLS for a client: the internal CA for the server's certificate (its name checked), and the client's own."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_verify_locations(ca)
    if cert is not None:
        ctx.load_cert_chain(cert, key)
    return ctx


def certificate_principal(der: bytes) -> Optional[str]:
    """The Kerberos principal of a certificate (DER): its id-pkinit-san otherName, None without one.

    Certificate = SEQUENCE {tbsCertificate, ...}; the extensions are the tbsCertificate's [3]; the subjectAltName's
    extnValue (an OCTET STRING, after an optional critical BOOLEAN) holds GeneralNames, whose otherName [0] is
    SEQUENCE-like: type-id OID, then the value in its [0] wrapper (RFC 5280 4.1, 4.2.1.6)."""
    tag, cert, _ = _read(der)
    tag_tbs, tbs, _ = _read(cert)
    if tag != 0x30 or tag_tbs != 0x30:
        raise ValueError("not a certificate")
    for tag, extensions in _items(tbs):
        if tag != 0xA3:
            continue
        _, sequence, _ = _read(extensions)
        for _, extension in _items(sequence):
            fields = list(_items(extension))
            if fields[0] != (0x06, _oid(SAN_OID)):
                continue
            if fields[-1][0] != 0x04:
                raise ValueError("a subjectAltName without its value")
            _, names, _ = _read(fields[-1][1])
            for tag_name, name in _items(names):
                if tag_name != 0xA0:  # otherName
                    continue
                tag_oid, oid, at = _read(name)
                if tag_oid == 0x06 and oid == _oid(KRB5_PRINCIPAL_OID):
                    return decode_principal(name[at:])
            return None
    return None


def peer_principal(sock) -> Optional[str]:
    """The principal of the peer on a TLS socket (its certificate's), None when it presented none."""
    der = sock.getpeercert(binary_form=True) if isinstance(sock, ssl.SSLSocket) else None
    return certificate_principal(der) if der else None


# ── the user ──

class Identity(NamedTuple):
    uid: str
    via: str                 # "token" (the site's sign-in), "acting-for", "key"
    caller: Optional[str]    # the principal of the channel's peer


class AuthError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def load_public_key(key) -> bytes:
    """The SSO's Ed25519 public key as its 32 bytes: from a PEM file's path (the site's sso-public.pem), from the
    PEM itself, or the 32 bytes as they are."""
    if isinstance(key, (str, Path)):
        key = Path(key).read_bytes()
    key = bytes(key)
    return key if len(key) == 32 else ed25519.public_key_from_pem(key)


class TokenError(ValueError):
    pass


_B64URL = re.compile(r"[A-Za-z0-9_-]*")


def _b64url(part: str) -> bytes:
    try:
        return base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))
    except (binascii.Error, ValueError) as e:
        raise TokenError("a part that is not base64url") from e


def verify_token(token: str, public_key: bytes, audience: str, issuer: str, leeway: float = LEEWAY,
                 now: Optional[float] = None) -> dict:
    """The claims of the site's sign-in token, a JWS in compact form (RFC 7515) signed with EdDSA (RFC 8037),
    checked as the site's backends check it (src/portal/tokens.py: pyjwt with algorithms ["EdDSA"], the audience,
    the issuer, the leeway, and exp, iat, sub, aud, iss required): the signature; exp after now - leeway; iat, and
    nbf when there is one, not after now + leeway; aud this audience (or a list holding it); iss the issuer; sub a
    string. TokenError says what failed."""
    parts = token.split(".")
    if len(parts) != 3 or not all(_B64URL.fullmatch(part) for part in parts):
        raise TokenError("not a JWS in compact form")
    try:
        header, claims = json.loads(_b64url(parts[0])), json.loads(_b64url(parts[1]))
    except ValueError as e:
        raise TokenError(f"a part that is not JSON: {e}") from e
    if not isinstance(header, dict) or not isinstance(claims, dict):
        raise TokenError("the header and the claims are JSON objects")
    if header.get("alg") != "EdDSA":
        raise TokenError(f"the algorithm {header.get('alg')!r} is not allowed")
    if "crit" in header:
        raise TokenError("critical header parameters are not understood here")
    if not ed25519.verify(public_key, f"{parts[0]}.{parts[1]}".encode("ascii"), _b64url(parts[2])):
        raise TokenError("the signature does not verify")
    for name in ("exp", "iat", "sub", "aud", "iss"):
        if name not in claims:
            raise TokenError(f'the token has no "{name}" claim')
    for name in ("exp", "iat", "nbf"):
        if name in claims and (isinstance(claims[name], bool) or not isinstance(claims[name], (int, float))):
            raise TokenError(f'"{name}" is not a number')
    now = time.time() if now is None else now
    if claims["exp"] <= now - leeway:
        raise TokenError("the token has expired")
    if claims["iat"] > now + leeway or claims.get("nbf", now) > now + leeway:
        raise TokenError("the token is not yet valid")
    audiences = [claims["aud"]] if isinstance(claims["aud"], str) else claims["aud"]
    if not isinstance(audiences, list) or audience not in audiences:
        raise TokenError(f"the token is not for {audience!r}")
    if claims["iss"] != issuer:
        raise TokenError(f"the token is not from {issuer!r}")
    if not isinstance(claims["sub"], str):
        raise TokenError('"sub" is not a string')
    return claims


class Authenticator:
    """Who a request is for. audience: this server's name in the site's tokens (aud); issuer and public_key: the
    SSO's (None: no tokens taken); acting_for: the caller principals allowed to name a user (X-Acting-For);
    api_keys: a file of lines "<sha256 hex of the key> <uid>" (None: no keys)."""

    def __init__(self, audience: str, issuer: Optional[str] = None, public_key=None, acting_for=(),
                 api_keys: Optional[str] = None):
        self.audience, self.issuer = audience, issuer
        self.public_key = None if public_key is None else load_public_key(public_key)
        if self.public_key is not None and not issuer:
            raise ValueError("the site's tokens are checked against their issuer: give it")
        self.acting_for = frozenset(acting_for)
        self.keys = {}
        if api_keys is not None:
            for line in Path(api_keys).read_text().splitlines():
                line = line.split("#", 1)[0].strip()
                if line:
                    digest, uid = line.split()
                    self.keys[digest.lower()] = uid

    def identify(self, headers, caller: Optional[str]) -> Identity:
        token = headers.get("X-Auth-Token")
        if token:
            if self.public_key is None:
                raise AuthError(401, "this server takes no sign-in tokens")
            try:
                claims = verify_token(token, self.public_key, self.audience, self.issuer)
            except TokenError as e:
                raise AuthError(401, f"sign-in token refused: {e}") from e
            return Identity(_uid(str(claims["sub"])), "token", caller)
        acting = headers.get("X-Acting-For")
        if acting:
            if caller is None or caller not in self.acting_for:
                raise AuthError(403, f"{caller or 'a caller without a principal'} may not act for users")
            return Identity(_uid(acting), "acting-for", caller)
        auth = headers.get("Authorization") or ""
        if auth.lower().startswith("bearer "):
            uid = self.keys.get(hashlib.sha256(auth[7:].strip().encode()).hexdigest())
            if uid is None:
                raise AuthError(401, "API key refused")
            return Identity(uid, "key", caller)
        raise AuthError(401, "no sign-in token, acting-for or API key")


def _uid(uid: str) -> str:
    if not UID.fullmatch(uid):
        raise AuthError(400, f"{uid!r} is not a user id")
    return uid


def key_digest(key: str) -> str:
    """The line an API key is kept by in a keys file (its SHA-256, hex)."""
    return hashlib.sha256(key.encode()).hexdigest()


# ── a client ──

class Client:
    """JSON and server-sent events over the channel. base_url: https://host:port[/prefix]; ca, cert, key: the
    internal CA and this client's certificate; token, acting_for or api_key: who the requests are for."""

    def __init__(self, base_url: str, ca: Optional[str] = None, cert: Optional[str] = None,
                 key: Optional[str] = None, token: Optional[str] = None, acting_for: Optional[str] = None,
                 api_key: Optional[str] = None, timeout: float = 600.0):
        u = urlsplit(base_url)
        self.scheme, self.host, self.port = u.scheme, u.hostname, u.port
        self.prefix = u.path.rstrip("/")
        self.context = client_context(ca, cert, key) if u.scheme == "https" else None
        self.timeout = timeout
        self.headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if token:
            self.headers["X-Auth-Token"] = token
        if acting_for:
            self.headers["X-Acting-For"] = acting_for
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"

    def _connection(self):
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, context=self.context, timeout=self.timeout)
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def request(self, method: str, path: str, body=None, headers=None):
        """(status, the decoded JSON body)."""
        conn = self._connection()
        try:
            conn.request(method, self.prefix + path, None if body is None else json.dumps(body),
                         {**self.headers, **(headers or {})})
            r = conn.getresponse()
            data = r.read()
            return r.status, (json.loads(data) if data else None)
        finally:
            conn.close()

    def stream(self, path: str, body, headers=None) -> Iterator[dict]:
        """The events of a server-sent stream (their JSON), until data: [DONE]; an error status raises."""
        conn = self._connection()
        try:
            conn.request("POST", self.prefix + path, json.dumps(body), {**self.headers, **(headers or {})})
            r = conn.getresponse()
            if r.status != 200:
                raise RuntimeError(f"{r.status}: {r.read().decode(errors='replace')}")
            while True:
                line = r.readline()
                if not line:
                    return
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    return
                yield json.loads(data)
        finally:
            conn.close()

    def chat(self, messages, model: Optional[str] = None, stream: bool = False, **params):
        """An OpenAI-style chat completion: the response's JSON, or its chunks as they come (stream)."""
        body = {"messages": messages, "stream": stream, **params}
        if model is not None:
            body["model"] = model
        if stream:
            return self.stream("/chat/completions", body)
        status, data = self.request("POST", "/chat/completions", body)
        if status != 200:
            raise RuntimeError(f"{status}: {data}")
        return data
