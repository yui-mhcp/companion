# :yum: Companion

![Python](https://img.shields.io/badge/python-3.12-blue.svg)
![License](https://img.shields.io/badge/licence-AGPL--3.0-green.svg)
![Version](https://img.shields.io/badge/version-0.2.0-orange.svg)
[![Tests](https://github.com/yui-mhcp/companion/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/yui-mhcp/companion/actions/workflows/tests.yml)

**Your own AI companion, with a 3D avatar and a long-term memory, on your own machine !** No sign-up, no cloud and no telemetry : you choose its personality in a small text file, and you talk to it from your browser :yum:

<p align="center">
  <img src="docs/rin.webp" alt="Rin is told a New Year's resolution, to learn the violin, and writes it in her notes. 40 days later, she is asked to guess what a first song was played on, and she remembers the violin" width="800">
</p>

Meet `Rin`, the example companion : tell her your New Year's resolution, talk about everything else for 40 days, and she still remembers it... with her own jokes about it ! :smile:

<sub>Real answers and a real note of `Rin` (a 9B model, with `examples/cards.yaml`), from one of several takes. The 40 days are simulated, the pace is edited, and the note is displayed on top of the page for the video.</sub>

## Quickstart

**What you need** : a GPU with about 9 GB of free VRAM, 15 GB of free disk space, `python 3.12`, `git` and [llama.cpp](https://github.com/ggml-org/llama.cpp). Neither the CUDA toolkit, `torch` nor `tensorflow` are required !

**Windows** (`PowerShell`)

```powershell
winget install --source winget llama.cpp
# only if you do not have them yet
winget install --source winget Python.Python.3.12
winget install --source winget Git.Git

# then, in a new terminal
git clone https://github.com/yui-mhcp/companion.git
cd companion
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -e ".[web,image]"

.venv\Scripts\python companion.py examples\memory.yaml --user "<your name>"
```

**Linux** (in a `python 3.12` environment)

```bash
git clone https://github.com/yui-mhcp/companion.git
cd companion
pip install -e ".[web,image]"

export LLAMA_SERVER=<path to llama-server>
python companion.py examples/memory.yaml --user "<your name>"
```

Then open http://localhost:8080 and say hello ! The models (about 7 GB) are downloaded at the first message, so the first answer takes a while (about 12 minutes on my laptop, the page shows the progress), and the next ones a few seconds ;)

To see her take notes, as in the video, start her with `examples/cards.yaml` instead of `examples/memory.yaml` (**[EXPERIMENTAL]**, see [the example companion](#the-example-companion)).

The [quickstart guide](QUICKSTART.md) describes each step, and what to do when something goes wrong. It has been tested on Linux and on Windows 10, with NVIDIA GPUs. If you try it on another platform, [tell me how it went](https://github.com/yui-mhcp/companion/issues/new/choose), even if everything worked : it helps a lot ! :smile:

## Does she really remember ?

A video only shows a good take, so here are some numbers ! `Rin` answered 50 questions of [LongMemEval](https://github.com/xiaowu0162/LongMemEval), a public benchmark about what was said in past conversations :

| Configuration     | Correct answers   |
| :---------------- | :---------------: |
| `minimal.yaml` (no memory)    | 0 / 50    |
| `memory.yaml` (RAG)    | 29 / 50   |
| `cards.yaml` (**[EXPERIMENTAL]**)     | **36 / 50**   |
| The same engine with a 27B model, and its own settings    | 44 / 50   |

**How to read them** : they compare the configurations with each other, not with the results published elsewhere. The histories are the `oracle` ones (only the past conversations useful to the question), from the shorter half of the benchmark. Each configuration has been played once, and the answers are graded by an LLM (`Claude Opus 5.6`) using the official procedure.

## Available features

| Feature       | Where     | Description   |
| :------------ | :-------- | :------------ |
| Persona       | `examples/persona.yaml`   | Who your companion is : a short text, in English and / or in French |
| Conversations | `models/nlu/conversations`    | Saved on your disk, and split into sessions |
| Memory        | `models/nlu/memory`   | Session summaries, episodic memory (past exchanges found again, even weeks later), and memory cards (**[EXPERIMENTAL]**) |
| 3D avatar     | `examples/avatar`, `web`  | Your companion in 3D, next to the conversation or face to face : she looks at you, and reacts to what is said. Any VRM 1.0 model can be used |
| Pictures      | `web`, `models/nlu`   | Send a picture, and talk about it |
| Web interface | `web`     | An installable web application (PWA), in English and in French |
| Tools and skills  | `models/nlu/tools`, `capabilities`    | **[EXPERIMENTAL]** Native / python tool calling, and skills : small python functions, run in their own isolated process |
| Runtimes      | `runtimes`    | `llama.cpp`, `TensorRT-LLM`, `TensorRT`, `ONNX`, `transformers` and `keras` |

**Known limitations** :
- `companion.py` is **text/image only** : the voice is not available yet, as it still requires `TensorRT` and a TTS model
- `companion.py` serves a single user, on a single machine
- The web interface accepts documents (`pdf`, `docx`, ...), but the example configurations do not read them yet
- The skills in python are not supported on Windows yet (the examples do not use them)
- On Windows, the accounts file of the gateway is only as private as its folder : keep it in your user folder
- The examples use a small model (9B) : it is fast, but it makes mistakes ! It may invent a detail, or claim that it cannot see a picture. A bigger model gives better results if your GPU allows it

## The example companion

Three configurations of `Rin` are provided in `examples/`, from the simplest to the most advanced :

| Config            | What she remembers    |
| :---------------- | :-------------------- |
| `minimal.yaml`    | The recent messages only : nothing is kept from one session to the next |
| `memory.yaml`     | The older messages are summarized, and the past exchanges are found again when they are relevant. **The one to start with !** |
| `cards.yaml`      | **[EXPERIMENTAL]** She also takes notes about people, places, projects, ... and keeps an agenda. A bigger model is recommended, as some notes of the 9B are wrong |

### Create your own companion

1. Copy `examples/persona.yaml` and `examples/memory.yaml` in a new folder (with `examples/avatar/` to keep the avatar, else remove the `bot` section of the config)
2. In `persona.yaml`, describe who your companion is. Keep it short, and describe how it *behaves* rather than what it should say
3. In `memory.yaml`, change its name (`agent`) and its language (`lang` : `en` or `fr`)
4. Start it : `python companion.py <your folder>/memory.yaml`

Each companion has its own data, in `data/<its name>/`, meaning that you can create as many of them as you want ! :yum:

### Give it a face

The avatar is a folder, given by the config :

```yaml
bot:
  avatar: avatar    # next to the config
```

To use your own model, e.g. created with [VRoid Studio](https://vroid.com/en/studio) (free) and exported in **VRM 1.0** :

1. Copy `examples/avatar/` next to your config
2. Replace `outfits/rin.vrm` by your model, and `portraits/rin.webp` by its picture (`webp` or `png`), shown while the model loads
3. Replace `icon.png` by its face (a square `png` of 512 px), the icon of the page
4. Update their names in `avatar.json`. You can add several `outfits`, and choose the `decor` : `dawn`, `clearing`, `snow` or `studio`

You can also try a folder without changing the config : `--avatar <folder>`. The facial expressions are made for the models of VRoid : the other ones work too, but with a more neutral face.

**Important Note** : `Rin` is an AI. She can be wrong, even when she sounds sure of herself, and she is neither a therapist nor an emergency service. If you are going through a difficult time, please talk to someone you trust, or call the emergency number of your country.

### A living example : Alva

[Alva](https://github.com/alvaelfe) is a little AI elf who learns one skill at a time, and she runs on this engine, with a bigger model and a configuration of her own. You can follow her on [Bluesky](https://bsky.app/profile/alvaelfe.be) and [X](https://x.com/alvaelfe), or [suggest her next skill](https://github.com/alvaelfe/skills) ! :yum:

## Your data

- The conversations and the memories are stored in `data/<name>/` (or in the `--data` folder) : keep this folder to keep them, delete it to start from scratch
- The model runs on your machine, so your messages are not sent to any service, and this project collects nothing about you
- The network is used to download the models, and to check their files on [Hugging Face](https://huggingface.co) at the start. Their library may add usage information to these requests (e.g. its version) : set `HF_HUB_DISABLE_TELEMETRY=1` to disable it
- The web page of `companion.py` is only reachable from your own machine. This is why it has no login, so do not expose its port on the internet ! To reach a companion from another device, the gateway of `web` protects it with accounts and passwords (without a ready-to-use entry point yet). See [SECURITY.md](SECURITY.md) for more details

## Installation

- [QUICKSTART.md](QUICKSTART.md) : the simplified guide, to talk to your companion with `llama.cpp`
- [INSTALLATION.md](INSTALLATION.md) : the complete guide (NVIDIA driver, CUDA, `mamba`, `TensorRT-LLM` and the deep-learning backends), required by the other models and runtimes

The base installation contains the LLM, its memory and its tools. Everything else is an optional extra :

```bash
pip install -e .[web]        # the web interface, required by `companion.py`
pip install -e .[image]      # cv2 / pillow-based utilities (utils/image)
pip install -e .[audio]      # utils/audio
pip install -e .[datasets]   # utils/datasets (tensorflow-datasets, pandas)

pip install -e .[discord]    # the Discord platform
pip install -e .[telegram]   # the Telegram platform
pip install -e .[bluesky]    # the Bluesky connector

pip install -e .[tf]         # keras + tensorflow (+ torch for checkpoint conversion)
pip install -e .[torch]      # keras + torch
pip install -e .[keras]      # alias of [tf]
pip install -e .[dev]        # test tooling (pytest & plugins)

# extras can be combined :
pip install -e .[web,image,dev]
```

### Testing

The tests use [`pytest`](https://docs.pytest.org/) and live in the `tests/` directory, mirroring the code. The LLM and bots tests run on fake runtimes : they require neither a GPU nor a model.

```bash
pip install -e .[web,image,dev]

pytest                       # run the whole suite
pytest -n auto               # run in parallel (pytest-xdist)
pytest -m "not slow"         # skip the slow / heavy tests
pytest tests/bots            # run a single subpackage
```

Tests are annotated with markers (declared in `pyproject.toml`) so the suite adapts to your environment : the `tensorflow`, `torch`, `keras`, `cv2` and `gpu` markers are **auto-skipped** when the corresponding dependency (or hardware) is missing.

## Project structure

<details>
<summary>Show the content of each folder</summary>

```bash
├── architectures            : `keras` model architectures (transformers, CRNN, EAST, YOLO, Tacotron-2, WaveGlow, ...)
├── bots                     : what makes a bot from the models
│   ├── core                     : the `Bot`, its commands, messages, events and resources
│   ├── features                 : what the bot can do (text chat, LLM, STT, TTS, ...)
│   └── platforms                : where the bot is reachable (web, Discord, Telegram, Jupyter)
├── capabilities             : what an agent can do in the outside world (experimental)
│   ├── connectors               : clients of the external services (Bluesky)
│   ├── skills                   : base skills (the format is ready, the skills will come later !)
│   └── tools                    : tools of the application (`create_skill`, `create_post`)
├── custom_train_objects     : custom objects used in training / testing (callbacks, losses, metrics, optimizers, ...)
├── docs                     : images of the documentation
├── examples                 : the example companion, `Rin`
│   ├── avatar                   : her 3D model and its animations (with their own licence)
│   ├── persona.yaml             : her personality, shared by the 3 configurations
│   ├── minimal.yaml             : level 1, the recent messages
│   ├── memory.yaml              : level 2, with a memory (the one to start with)
│   └── cards.yaml               : level 3, with memory cards (experimental)
├── loggers                  : custom utilities for the `logging` module
├── models                   : main directory for model classes
│   ├── core                     : the `BaseModel` foundation (mixins + saving / migration utils)
│   ├── detection                : object / text detection (`YOLO`, `EAST`)
│   ├── encoder                  : text / audio embedding models and the RAG utilities
│   ├── example                  : a simple MNIST classifier, to learn how to use the `BaseModel`
│   ├── nlu                      : the LLM : conversations, memory, tools, skills, prompts, evaluation, ...
│   ├── ocr                      : Optical Character Recognition (`CRNN`)
│   ├── stt                      : Speech-To-Text (`Whisper`)
│   └── tts                      : Text-To-Speech (`Tacotron-2`, `SV2TTS`, `WaveGlow`)
├── runtimes                 : the engines running the models
│   ├── llama_cpp                : GGUF models, through `llama-server`
│   ├── trt_llm                  : `TensorRT-LLM` models, through its `LLM API`
│   └── *_runtime.py             : `keras`, `transformers`, `ONNX`, `TensorRT` and `saved_model` runtimes
├── tests                    : `pytest` suite mirroring the code
├── utils                    : shared data-processing / keras utilities (audio, image, text, databases, threading, ...)
├── web                      : the web interface (PWA) and its gateway
├── companion.py             : the entry point : your companion, on your machine
├── CHANGELOG.md             : project-specific changelog
├── CITATION.cff             : citation metadata
├── CONTRIBUTING.md          : contribution guidelines
├── INSTALLATION.md          : complete GPU environment installation guide (all projects)
├── LICENCE                  : project license file
├── pyproject.toml           : project metadata, dependencies and tooling config
├── QUICKSTART.md            : simplified installation guide (llama.cpp only)
├── README.md                : this file
├── SECURITY.md              : security policy, and how to report a vulnerability
└── __version__.py           : single-source project version
```

</details>

The `Discord` / `Telegram` platforms, the voice features and the gateway (accounts, access from a phone) are provided in `bots` and `web`, but there is no ready-to-use entry point for them yet !

## The specialized repositories

`companion` is the **main repository** of the [yui-mhcp](https://github.com/yui-mhcp) projects : the complete codebase lives here (LLM, memory, tools, embeddings, OCR, detection, STT, TTS, ...), and it covers a wide range of topics. To make it easier to learn / experiment with a single one, each domain also has its own repository, with its dedicated documentation, notebooks and learning resources :

| Repository    | Domain    |
| :------------ | :-------- |
| [language_models](https://github.com/yui-mhcp/language_models)    | Large Language Models (LLM), RAG, tool calling and memory |
| [encoders](https://github.com/yui-mhcp/encoders)                  | Text / audio embeddings and information retrieval |
| [speech_to_text](https://github.com/yui-mhcp/speech_to_text)      | Speech-To-Text (STT) |
| [text_to_speech](https://github.com/yui-mhcp/text_to_speech)      | Text-To-Speech (TTS) |
| [ocr](https://github.com/yui-mhcp/ocr)                            | Optical Character Recognition (OCR) |
| [detection](https://github.com/yui-mhcp/detection)                | Object / text detection |
| [base_dl_project](https://github.com/yui-mhcp/base_dl_project)    | The `BaseModel` interface, and how to create your own model |
| [data_processing](https://github.com/yui-mhcp/data_processing)    | Audio / image / text processing, plots, datasets and generic utilities |

**Important Note** : these repositories are **read-only** copies, updated at each release. Issues and pull requests are welcome [here](https://github.com/yui-mhcp/companion/issues) ! ;)

## TO-DO list

- [x] Make the TO-DO list
- [x] Create an example companion
- [x] Support `llama.cpp`, to run on smaller GPUs
- [x] Add a memory (summaries, episodic recall, memory cards)
- [x] Support multiple languages in the web interface (`en` / `fr`)
- [x] Give a 3D avatar to the companion
- [ ] Add the voice to `companion.py`
- [ ] Add a ready-to-use entry point for `Discord` and `Telegram`
- [ ] Read the documents sent to the example companion
- [ ] Provide the first base skills
- [ ] Find the smallest model writing reliable memory cards

Check the [CHANGELOG](CHANGELOG.md) file for the latest updates of this project, and the [global CHANGELOG](https://github.com/yui-mhcp/yui-mhcp/blob/main/CHANGELOG.md) for a cross-project overview ! :yum:

## Contributing

Everything is welcome : an installation report, a bug, an idea, a translation, or a whole new feature ! :yum: The [contribution guide](CONTRIBUTING.md) explains how it works.

## Contacts and licence

Contacts:
- **Mail**: `yui-mhcp@tutanota.com`
- **[Discord](https://discord.com)**: yui0732

This project is licensed under the GNU Affero General Public License v3.0 (AGPL-3.0). See the [LICENCE](LICENCE) file for details.

This license allows you to use, modify, and distribute the code, as long as you include the original copyright and license notice in any copy of the software/source. Additionally, if you modify the code and distribute it, or run it on a server as a service, you must make your modified version available under the same license.

The avatar of `Rin` (`examples/avatar/`) is **not** covered by this license : you can use, share and modify it with credit, under the conditions of [its own licence](examples/avatar/LICENSE.md). Its animations are made by [Quaternius](https://quaternius.com) (CC0). It is displayed thanks to [three.js](https://github.com/mrdoob/three.js) and [three-vrm](https://github.com/pixiv/three-vrm) (MIT).

For more information about the AGPL-3.0 license, please visit [the official website](https://www.gnu.org/licenses/agpl-3.0.html)

## Citation

If you find this project useful in your work, please add this citation to give it more visibility! :yum:

```bibtex
@misc{yui-companion,
    author  = {yui-mhcp},
    title   = {{Companion}: An Open-Source Engine for Local {AI} Companions with Long-Term Memory},
    year    = {2026},
    publisher   = {GitHub},
    howpublished    = {\url{https://github.com/yui-mhcp/companion}}
}
```
