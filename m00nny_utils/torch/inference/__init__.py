"""Inference: an engine that serves several sessions on one model.

 - kv.py: KVStore, the sessions' caches (one a session; the most recently used kept on the device, the rest
   written to disk, or held in host memory when it is given room).
 - cache.py: MetaCache, the caches whose rows are batched (MetaTensor keys and values by position).
 - attention.py: the attention function put in a transformers model's place (META).
 - engine.py: Engine (requests continuing their sessions, served in turn), Sampling, build (the device's bytes
   planned between the weights and the caches at run time).
 - server.py: the engine over OpenAI-compatible HTTP on the channel of system/channel.py (mTLS with the internal
   CA, the user from the site's sign-in token, a service acting for them, or an API key); run as
   python -m m00nny_utils.torch.inference.server.
"""
from .kv import KVStore, SessionKV, kv_budget
from .engine import Control, Engine, Request, Sampling, build

__all__ = ["KVStore", "SessionKV", "kv_budget", "Control", "Engine", "Request", "Sampling", "build"]
