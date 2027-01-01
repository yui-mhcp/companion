# :yum: CHANGELOG :yum:

This file tracks the major updates of the [companion](https://github.com/yui-mhcp/companion) project. For the global, cross-project overview of all the `yui-mhcp` repositories, see the [central CHANGELOG](https://github.com/yui-mhcp/yui-mhcp/blob/main/CHANGELOG.md) :smile:

## [v0.2.0] - 01/01/2027 - New Year update ! :yum:

`Rin` gets a face, and she is now at home on Windows too ! :smile:

### Major updates

- `Rin` now has a **3D avatar** ! :yum: She looks at you, listens while you write, and reacts to the conversation : next to the message box, or face to face in a large panel with her own decor
- You can give a face to your own companion, with any `VRM 1.0` model (`bot.avatar` in the config, or the `--avatar` option) : see [Give it a face](README.md#give-it-a-face)
- **Windows** is now supported ! The [quickstart guide](QUICKSTART.md) gives all the commands (tested on Windows 10, with an NVIDIA GPU)
- The memory of `Rin` is now measured, on 50 questions of `LongMemEval` : see [the results](README.md#does-she-really-remember-) !
- The page now shows the progress of the first start : the download of the models (with the time left), then their loading
- The pretrained models of the [TTS](https://github.com/yui-mhcp/text_to_speech), [OCR](https://github.com/yui-mhcp/ocr), [detection](https://github.com/yui-mhcp/detection) and [speaker verification](https://github.com/yui-mhcp/encoders) are now published on [Hugging Face](https://huggingface.co/yui-mhcp), and automatically downloaded at their first use
- **[EXPERIMENTAL]** The memory cards can be reorganized when they become too long (disabled by default, see the [language_models CHANGELOG](https://github.com/yui-mhcp/language_models/blob/main/CHANGELOG.md))

### Minor updates

- The web interface has been cleaned and split into smaller modules, making it easier to read and modify
- The avatar of `Rin` has [its own licence](examples/avatar/LICENSE.md) : you can use, share and modify it with credit

### Bugs fixed

- `Rin` now knows the name given by `--user`
- A message sent while the models are loading is now correctly displayed when the page is reloaded

### Known limitations

- The skills in python are not supported on Windows yet (the example configurations do not use them)

The next steps are in the [TO-DO list](README.md#to-do-list), and your ideas are welcome too ! :smile:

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
