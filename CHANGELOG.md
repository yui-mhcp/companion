# :yum: CHANGELOG :yum:

This file tracks the major updates of the [companion](https://github.com/yui-mhcp/companion) project. For the global, cross-project overview of all the `yui-mhcp` repositories, see the [central CHANGELOG](https://github.com/yui-mhcp/yui-mhcp/blob/main/CHANGELOG.md) :smile:

## [v0.1.0] - 25/12/2026 - Christmas update ! :yum:

First release of `companion`, the new main repository of the `yui-mhcp` projects ! It contains the complete codebase, and a new promise : your own AI companion, on your own machine :smile:

### Major updates

- New `companion.py` entry point : `python companion.py examples/memory.yaml`, then http://localhost:8080. A single process runs the model, the memory and the web interface, without sign-up nor cloud
- Meet `Rin`, the example companion (`examples/`) : a persona in English and in French, and 3 levels of configuration (`minimal`, `memory` and `cards`)
- New `llama_cpp` runtime (`runtimes/llama_cpp/`) : quantized (`GGUF`) language and embedding models, through `llama-server`. The CUDA toolkit, `torch` and `tensorflow` are not required anymore to run an LLM !
- New [quickstart guide](QUICKSTART.md) : a simplified installation, with `llama.cpp` only
- The `bots` module is published : the `Bot` core, its features (text chat, LLM, STT, TTS, ...) and its platforms (web, Discord, Telegram and Jupyter)
- The `web` module is published : an installable web application (PWA) in English and in French, and its gateway (accounts, access from another device)
- **[EXPERIMENTAL]** New `capabilities` module : the tools (`create_skill`, `create_post`) and connectors (`Bluesky`) of the application
- The [other repositories](README.md#the-specialized-repositories) become read-only copies of this one, each specialized in a single domain. Their own changelogs describe the updates of their modules, notably the [language_models CHANGELOG](https://github.com/yui-mhcp/language_models/blob/main/CHANGELOG.md) for the LLM, its memory and its skills

### Known limitations

- `companion.py` is text only, for a single user on a single machine
- The documents sent to the example companion are not read yet
- The memory cards are experimental : some notes written by a 9B model are wrong
- Only tested on Linux with an NVIDIA GPU
