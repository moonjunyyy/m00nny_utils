"""The engine served over HTTP: OpenAI-compatible endpoints (/v1/chat/completions, /v1/completions, /v1/models),
streamed as server-sent events when asked, on the channel of system/channel.py — TLS with certificates of the
internal CA on both ends, and the user of each request named by the site's sign-in token, by a service allowed
to act for users, or by an API key.

A conversation is a session of the engine. Every request carries the whole conversation, as the API does, and
the session's cache keeps what it has already computed of it. The session belongs to the user: the request's
`session` field (an extension of the API) or its X-Session-Id header names it; without either, the first
SESSION_PREFIX tokens of the conversation do, so that conversations that begin alike share what they computed.
The extension field `adapter` chooses the session's adapters (Engine.set_adapter: a name, a dict of names and
weights, {} for none).

The text is the tokenizer's: a chat is rendered by its chat template, the reply decoded as it comes (a decoding
that ends in an unfinished character waits for the next token); `stop` strings cut the reply where the first of
them begins, and the model's own end tokens end it.

Run it: python -m m00nny_utils.torch.inference.server --model <checkpoint folder or hub id> --kv-bytes ...
--kv-dir ... --cert server.pem --key server.key --ca ca.pem --audience inference --issuer <the SSO>
--sso-public-key sso-public.pem [--acting-for portal/service@REALM ...] [--api-keys keys.txt].

Where the site's apps reach it: through the site's nginx, as any backend of the site (an [[app]] whose audience
is this server's --audience: nginx puts the user's token in X-Auth-Token and goes upstream over TLS with a client
certificate of the internal CA — proxy_ssl_certificate, proxy_ssl_trusted_certificate, proxy_ssl_verify on); from
a service of the site with its own certificate, naming the user in X-Acting-For (its principal in --acting-for);
or from an OpenAI-style client (the site's agent providers: base_url https://<host>:<port>/v1) with a user's API
key, its client certificate given to the channel. system/channel.Client speaks to it in each of these ways.
"""
import argparse
import hashlib
import json
import socket
import ssl
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

from ...system.channel import AuthError, Authenticator, peer_principal, server_context
from ...system.log import Log
from .engine import Sampling

log = Log(name="server")

SESSION_PREFIX = 64  # tokens of a conversation that name its session when the request names none
MAX_BODY = 16 << 20


class HTTPError(Exception):
    def __init__(self, status: int, message: str, kind: str = "invalid_request_error"):
        super().__init__(message)
        self.status, self.kind = status, kind


def stop_tokens(tokenizer, model=None) -> set:
    """The model's end tokens: its generation config's eos_token_id (one or several) and the tokenizer's."""
    ids = set()
    config = getattr(model, "generation_config", None)
    for source in (getattr(config, "eos_token_id", None), getattr(tokenizer, "eos_token_id", None)):
        if source is None:
            continue
        ids.update(source if isinstance(source, (list, tuple, set)) else [source])
    return {int(i) for i in ids}


class Server:
    """`engine` served on (host, port). tokenizer: the model's (a transformers tokenizer with its chat template);
    authenticator: who each request is for (system/channel.Authenticator); ssl_context: the channel's TLS
    (server_context; None serves plain HTTP — for a test on one machine only)."""

    def __init__(self, engine, tokenizer, model_name: str, authenticator: Authenticator, host: str = "127.0.0.1",
                 port: int = 0, ssl_context=None, max_tokens: int = 1024, stop_ids=None,
                 handshake_timeout: float = 10.0):
        self.engine, self.tokenizer, self.model_name = engine, tokenizer, model_name
        self.authenticator, self.ssl_context = authenticator, ssl_context
        self.max_tokens = max_tokens
        self.stop_ids = set(stop_ids) if stop_ids is not None else stop_tokens(tokenizer, engine.model)
        self.handshake_timeout = handshake_timeout
        self._adapters: dict = {}   # session id -> the adapter spec last set
        self._lock = threading.Lock()
        server = self

        class _HTTP(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

            def finish_request(self, request, client_address):
                # the TLS handshake in the connection's own thread: a slow or refused peer holds no other
                tls = None
                if server.ssl_context is not None:
                    request.settimeout(server.handshake_timeout)
                    try:
                        tls = request = server.ssl_context.wrap_socket(request, server_side=True)
                    except (ssl.SSLError, OSError) as e:
                        log.info(f"{client_address[0]}: TLS refused ({type(e).__name__}: {e})")
                        return
                    request.settimeout(None)
                try:
                    self.RequestHandlerClass(request, client_address, self)
                finally:
                    if tls is not None:
                        try:
                            tls.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                        tls.close()

        self.httpd = _HTTP((host, port), _handler(self))
        self.address = self.httpd.server_address[:2]
        self._thread = None

    @property
    def url(self) -> str:
        scheme = "https" if self.ssl_context is not None else "http"
        return f"{scheme}://{self.address[0]}:{self.address[1]}/v1"

    def start(self):
        """Serve in a thread of its own."""
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="m00nny-server", daemon=True)
        self._thread.start()
        return self

    def serve_forever(self):
        self.httpd.serve_forever()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        if self._thread is not None:
            self._thread.join()

    # ── the API ──

    def models(self):
        return {"object": "list", "data": [{"id": self.model_name, "object": "model", "created": 0,
                                            "owned_by": "m00nny"}]}

    def prepare(self, identity, body, headers, chat: bool):
        """(session id, the tokens of the conversation, the request's settings)."""
        if body.get("n", 1) != 1:
            raise HTTPError(400, "n other than 1 is not served")
        model = body.get("model")
        if model is not None and model != self.model_name:
            raise HTTPError(404, f"no model {model!r} (this server has {self.model_name!r})", "not_found_error")
        if chat:
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                raise HTTPError(400, "messages: a list of messages")
            for m in messages:
                if not isinstance(m, dict) or "role" not in m:
                    raise HTTPError(400, "each message has a role and content")
                if isinstance(m.get("content"), list):  # content parts: the text ones
                    m["content"] = "".join(p.get("text", "") for p in m["content"] if isinstance(p, dict))
            ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
            if isinstance(ids, dict) or hasattr(ids, "keys"):
                ids = ids["input_ids"]
        else:
            prompt = body.get("prompt")
            if isinstance(prompt, list) and all(isinstance(t, int) for t in prompt):
                ids = prompt
            elif isinstance(prompt, str):
                ids = self.tokenizer(prompt)["input_ids"]
            else:
                raise HTTPError(400, "prompt: a string or a list of token ids")
        ids = [int(t) for t in (ids[0] if ids and isinstance(ids[0], list) else ids)]
        if not ids:
            raise HTTPError(400, "the conversation has no tokens")
        named = body.get("session") or headers.get("X-Session-Id")
        if named is not None and not isinstance(named, str):
            raise HTTPError(400, "session: a string")
        tail = named or ("~" + hashlib.sha256(json.dumps(ids[:SESSION_PREFIX]).encode()).hexdigest()[:24])
        session = f"{identity.uid}/{tail}"
        n = body.get("max_completion_tokens", body.get("max_tokens", self.max_tokens))
        if not isinstance(n, int) or n < 1:
            raise HTTPError(400, "max_tokens: a positive integer")
        stop = body.get("stop") or []
        stop = [stop] if isinstance(stop, str) else list(stop)
        if not all(isinstance(s, str) and s for s in stop):
            raise HTTPError(400, "stop: a string or a list of strings")
        try:
            sampling = Sampling(temperature=float(body.get("temperature", 0.0) or 0.0),
                                top_p=float(body.get("top_p", 1.0) or 1.0),
                                seed=None if body.get("seed") is None else int(body["seed"]))
        except (TypeError, ValueError) as e:
            raise HTTPError(400, f"sampling: {e}") from e
        if "adapter" in body:
            spec = body["adapter"]
            if spec is not None and not isinstance(spec, (str, dict)):
                raise HTTPError(400, "adapter: a name, a dict of names and weights, {} or null")
            with self._lock:
                changed = self._adapters.get(session, None) != spec
                if changed:
                    self._adapters[session] = spec
            if changed:
                try:
                    self.engine.set_adapter(session, spec).wait(60)
                except (ValueError, KeyError) as e:
                    raise HTTPError(400, f"adapter: {e}") from e
        return session, ids, dict(max_new_tokens=n, sampling=sampling, stop=stop)

    def generate(self, session, ids, settings):
        """The request and a generator of (text delta, finish reason or None) as the reply comes."""
        r = self.engine.submit(session, ids, settings["max_new_tokens"], settings["sampling"], self.stop_ids)
        stops = settings["stop"]
        hold = max((len(s) for s in stops), default=1) - 1

        def pieces():
            out, sent, finish = [], 0, None
            r.used = 0  # the reply's tokens (what a stop string cut stays counted)
            try:
                for t in r:
                    out.append(t)
                    r.used = len(out)
                    text = self.tokenizer.decode(out, skip_special_tokens=True)
                    cut = min((i for i in (text.find(s) for s in stops) if i >= 0), default=-1)
                    if cut >= 0:
                        r.cancel()
                        if cut > sent:
                            yield text[sent:cut], None
                        sent, finish = cut, "stop"
                        break
                    ready = len(text) - hold
                    if text.endswith("\ufffd"):
                        ready = min(ready, len(text) - 1)
                    if ready > sent:
                        yield text[sent:ready], None
                        sent = ready
                if finish is None:
                    text = self.tokenizer.decode(out, skip_special_tokens=True)
                    if len(text) > sent:
                        yield text[sent:], None
                    finish = "length" if len(out) >= settings["max_new_tokens"] else "stop"
            except GeneratorExit:
                r.cancel()
                raise
            yield "", finish
        return r, pieces()


def _handler(server: Server):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "m00nny-inference"

        def log_message(self, fmt, *args):
            log.info(f"{self.address_string()} {fmt % args}")

        # ── replies ──

        def _send(self, status, obj, close=False):
            data = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            if close:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def _error(self, status, message, kind="invalid_request_error"):
            # the connection ends with a refusal: a body not read would be taken for the next request
            self.close_connection = True
            self._send(status, {"error": {"message": message, "type": kind, "code": status}}, close=True)

        def _identity(self):
            caller = peer_principal(self.connection)
            return server.authenticator.identify(self.headers, caller)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                raise HTTPError(413, "request body too large")
            try:
                return json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError as e:
                raise HTTPError(400, f"the body is not JSON: {e}") from e

        def _guarded(self, fn):
            try:
                fn()
            except AuthError as e:
                self._error(e.status, str(e), "authentication_error" if e.status == 401 else "permission_error")
            except HTTPError as e:
                self._error(e.status, str(e), e.kind)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:  # the request fails; the server goes on
                log.error(f"{self.path}: {type(e).__name__}: {e}")
                try:
                    self._error(500, f"{type(e).__name__}: {e}", "server_error")
                except OSError:
                    pass

        # ── routes ──

        def do_GET(self):
            def run():
                if self.path in ("/health", "/v1/health"):
                    return self._send(200, {"status": "ok"})
                self._identity()
                if self.path == "/v1/models":
                    return self._send(200, server.models())
                raise HTTPError(404, f"no {self.path}", "not_found_error")
            self._guarded(run)

        def do_POST(self):
            def run():
                identity = self._identity()
                if self.path == "/v1/chat/completions":
                    chat = True
                elif self.path == "/v1/completions":
                    chat = False
                else:
                    raise HTTPError(404, f"no {self.path}", "not_found_error")
                body = self._body()
                session, ids, settings = server.prepare(identity, body, self.headers, chat)
                rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex
                created = int(time.time())
                r, pieces = server.generate(session, ids, settings)
                if body.get("stream"):
                    usage = bool((body.get("stream_options") or {}).get("include_usage"))
                    return self._stream(rid, created, chat, r, pieces, len(ids), usage)
                text, finish = [], None
                for piece, end in pieces:
                    text.append(piece)
                    finish = end or finish
                if r.error is not None:
                    raise r.error
                content = "".join(text)
                kind = "chat.completion" if chat else "text_completion"
                choice = ({"index": 0, "message": {"role": "assistant", "content": content},
                           "finish_reason": finish} if chat else
                          {"index": 0, "text": content, "finish_reason": finish, "logprobs": None})
                self._send(200, {"id": rid, "object": kind, "created": created, "model": server.model_name,
                                 "choices": [choice], "usage": _usage(len(ids), r.used)})
            self._guarded(run)

        def _stream(self, rid, created, chat, r, pieces, prompt_tokens, usage):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            kind = "chat.completion.chunk" if chat else "text_completion"

            def event(choice, extra=None):
                obj = {"id": rid, "object": kind, "created": created, "model": server.model_name,
                       "choices": [choice] if choice is not None else []}
                if extra:
                    obj.update(extra)
                self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                self.wfile.flush()
            try:
                if chat:
                    event({"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None})
                for piece, end in pieces:
                    if piece:
                        event({"index": 0, "delta": {"content": piece}, "finish_reason": None} if chat else
                              {"index": 0, "text": piece, "finish_reason": None, "logprobs": None})
                    if end is not None:
                        event({"index": 0, "delta": {}, "finish_reason": end} if chat else
                              {"index": 0, "text": "", "finish_reason": end, "logprobs": None})
                if usage:
                    event(None, {"usage": _usage(prompt_tokens, r.used)})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, socket.timeout):
                r.cancel()  # the client went away: the engine stops this request
                pieces.close()
            except Exception as e:  # the headers are sent: the error goes as an event, and the stream ends
                log.error(f"{rid}: {type(e).__name__}: {e}")
                r.cancel()
                try:
                    self.wfile.write(b"data: " + json.dumps({"error": {"message": f"{type(e).__name__}: {e}",
                                                                       "type": "server_error"}}).encode() + b"\n\n")
                    self.wfile.flush()
                except OSError:
                    pass

    return Handler


def _usage(prompt, completion):
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}


# ── the command ──

def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m m00nny_utils.torch.inference.server",
                                description="The inference engine over OpenAI-compatible HTTP, on the internal "
                                            "CA's mTLS channel.")
    p.add_argument("--model", required=True, help="checkpoint folder or hub id (a transformers causal LM)")
    p.add_argument("--name", help="the model's name in the API (default: --model)")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8443)
    p.add_argument("--kv-bytes", type=int, required=True, help="device bytes for the sessions' caches")
    p.add_argument("--kv-dir", required=True, help="where pushed-out caches are written")
    p.add_argument("--host-kv-bytes", type=int, default=0)
    p.add_argument("--device")
    p.add_argument("--budget", type=int, help="device bytes for weights and caches (default: what is free)")
    p.add_argument("--reserve", type=int, default=0, help="device bytes kept for the activations")
    p.add_argument("--quantize", action="append", default=[], metavar="REGEX",
                   help="parameters held in 4 bits (by name; repeatable)")
    p.add_argument("--quantize-group", type=int, default=32)
    p.add_argument("--prefill-chunk", type=int)
    p.add_argument("--max-batch", type=int)
    p.add_argument("--max-tokens", type=int, default=1024, help="the reply's length when a request names none")
    p.add_argument("--cert", help="this server's certificate (PEM)")
    p.add_argument("--key", help="its private key (PEM)")
    p.add_argument("--ca", help="the internal CA (PEM): the clients' certificates are checked against it")
    p.add_argument("--client-certs", choices=("required", "optional"), default="required")
    p.add_argument("--insecure-http", action="store_true", help="plain HTTP, no TLS (one machine, tests)")
    p.add_argument("--audience", default="inference", help="this server in the site's tokens (aud)")
    p.add_argument("--issuer", help="the SSO in the site's tokens (iss)")
    p.add_argument("--sso-public-key", help="the SSO's Ed25519 public key (PEM)")
    p.add_argument("--acting-for", action="append", default=[], metavar="PRINCIPAL",
                   help="a caller principal allowed to act for users (repeatable)")
    p.add_argument("--api-keys", help='a file of lines "<sha256 hex of a key> <uid>"')
    a = p.parse_args(argv)
    if a.insecure_http:
        ctx = None
    elif a.cert and a.key and a.ca:
        ctx = server_context(a.cert, a.key, a.ca, a.client_certs)
    else:
        p.error("--cert, --key and --ca, or --insecure-http")
    auth = Authenticator(a.audience, a.issuer, a.sso_public_key, a.acting_for, a.api_keys)
    from transformers import AutoTokenizer
    from .engine import build
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    engine = build(a.model, a.kv_dir, a.kv_bytes, device=a.device, budget=a.budget, reserve=a.reserve,
                   host_kv_bytes=a.host_kv_bytes, quantize_ids=a.quantize, quantize_group=a.quantize_group,
                   prefill_chunk=a.prefill_chunk, max_batch=a.max_batch)
    server = Server(engine, tokenizer, a.name or a.model, auth, a.host, a.port, ctx, max_tokens=a.max_tokens)
    log.info(f"serving {server.model_name} on {server.url}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.httpd.server_close()
        engine.close()


if __name__ == "__main__":
    main()
