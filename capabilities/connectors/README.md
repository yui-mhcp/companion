# Connectors

The clients of the external services, one folder per service. See the docstring of `__init__.py` for the contract.

- `bluesky/` : `login`, `post` under a record key, `find_post`, `new_tid` (the SDK `atproto`), used by the target
  `bluesky` of `create_post`.

The contract :

- a library, never a tool of the model : the tools call it to act (outgoing), the platforms of the bots to listen
  (incoming) ;
- imports `utils` only (checked by `tests/test_layers.py`), its client library imported lazily ;
- its credentials as arguments (never a file of secrets), plain data in and out (never an object of a tool) ;
- its tests in `tests/capabilities/connectors/<service>/`, against a fake transport (never the network).
