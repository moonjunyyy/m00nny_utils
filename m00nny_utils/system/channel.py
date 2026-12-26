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
"""
import hashlib
import http.client
import json
import re
import ssl
from pathlib import Path
from typing import Iterator, NamedTuple, Optional
from urllib.parse import urlsplit

KRB5_PRINCIPAL_OID = "1.3.6.1.5.2.2"  # id-pkinit-san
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
    # (tag, content, the index after it)
    tag, n = der[at], der[at + 1]
    at += 2
    if n & 0x80:
        k = n & 0x7F
        n = int.from_bytes(der[at:at + k], "big")
        at += k
    return tag, der[at:at + n], at + n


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
    """The Kerberos principal of a certificate (DER): its id-pkinit-san otherName, None without one."""
    from cryptography import x509
    from cryptography.x509.oid import ObjectIdentifier

    cert = x509.load_der_x509_certificate(der)
    try:
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except x509.ExtensionNotFound:
        return None
    for name in san.get_values_for_type(x509.OtherName):
        if name.type_id == ObjectIdentifier(KRB5_PRINCIPAL_OID):
            return decode_principal(name.value)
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


def load_public_key(path: str):
    from cryptography.hazmat.primitives.serialization import load_pem_public_key
    return load_pem_public_key(Path(path).read_bytes())


class Authenticator:
    """Who a request is for. audience: this server's name in the site's tokens (aud); issuer and public_key: the
    SSO's (None: no tokens taken); acting_for: the caller principals allowed to name a user (X-Acting-For);
    api_keys: a file of lines "<sha256 hex of the key> <uid>" (None: no keys)."""

    def __init__(self, audience: str, issuer: Optional[str] = None, public_key=None, acting_for=(),
                 api_keys: Optional[str] = None):
        self.audience, self.issuer = audience, issuer
        self.public_key = load_public_key(public_key) if isinstance(public_key, (str, Path)) else public_key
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
            import jwt
            try:
                claims = jwt.decode(token, self.public_key, algorithms=["EdDSA"], audience=self.audience,
                                    issuer=self.issuer, leeway=LEEWAY,
                                    options={"require": ["exp", "iat", "sub", "aud", "iss"]})
            except jwt.PyJWTError as e:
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
