# :yum: Quickstart guide

This guide is the simplest way to talk to your own companion : `python`, [llama.cpp](https://github.com/ggml-org/llama.cpp), and that's it ! You need neither the CUDA toolkit, `torch`, `tensorflow` nor `TensorRT-LLM`. For these ones, see the [complete installation guide](INSTALLATION.md).

**What you need** :
- `python 3.12` and `git`
- About 9 GB of free VRAM, and 15 GB of free disk space
- An up-to-date GPU driver

This guide has been tested on **Linux (Debian 13)** and on **Windows 10 (RTX 3080 Laptop, 16 GB)**, in 2026-12. The other platforms are supported by `llama.cpp`, but they have not been tested with this project yet : feel free to [open an issue](https://github.com/yui-mhcp/companion/issues/new/choose) to tell me if it works for you ! :smile:

Each step has its **Linux** commands (`bash`) and its **Windows** ones (`PowerShell`, to open from the start menu).

## 1. Install llama.cpp

`llama.cpp` runs the models, through its `llama-server` program. You do not have to compile it !

### Windows

```powershell
winget install --source winget llama.cpp
```

**Open a new terminal**, then check that your GPU is listed :

```powershell
llama-server --list-devices
```

That's it, the companion finds it by itself ! This version uses `Vulkan`, which is made for the NVIDIA, AMD and Intel GPUs. On my laptop (NVIDIA), it is almost as fast as the CUDA one : 32 tokens/s instead of 35 to 37 :smile:

<details>
<summary>With an NVIDIA GPU, you can use the CUDA version instead (optional)</summary>

```powershell
$BUILD = "b13604"
$URL = "https://github.com/ggml-org/llama.cpp/releases/download/$BUILD"

mkdir $HOME\llama.cpp
cd $HOME\llama.cpp
curl.exe -L -O "$URL/llama-$BUILD-bin-win-cuda-13.5-x64.zip"
curl.exe -L -O "$URL/cudart-llama-bin-win-cuda-13.5-x64.zip"
# in the same folder : without the CUDA libraries, it silently runs on the CPU
Expand-Archive "llama-$BUILD-bin-win-cuda-13.5-x64.zip" -DestinationPath .
Expand-Archive "cudart-llama-bin-win-cuda-13.5-x64.zip" -DestinationPath .

# must list your GPU
.\llama-server.exe --list-devices
```

Then tell the companion where it is, for this terminal and for the next ones :

```powershell
$env:LLAMA_SERVER = "$HOME\llama.cpp\llama-server.exe"
setx LLAMA_SERVER $env:LLAMA_SERVER
```

</details>

### Linux + NVIDIA GPU

```bash
BUILD=b13604
URL=https://github.com/ggml-org/llama.cpp/releases/download/$BUILD
ARCHIVE=llama-$BUILD-bin-ubuntu-cuda-13.5-x64.tar.gz

mkdir -p ~/llama.cpp && cd ~/llama.cpp
wget $URL/$ARCHIVE $URL/cudart-$ARCHIVE
tar xzf $ARCHIVE && tar xzf cudart-$ARCHIVE
# the CUDA libraries must be next to the program : without them, it silently runs on the CPU
cp cudart-llama-$BUILD-bin-ubuntu-cuda-13.5-x64/lib* llama-$BUILD/

# must list your GPU
llama-$BUILD/llama-server --list-devices
```

Then tell the companion where it is :

```bash
export LLAMA_SERVER=$HOME/llama.cpp/llama-$BUILD/llama-server
# to keep it in your next terminals
echo "export LLAMA_SERVER=$LLAMA_SERVER" >> ~/.bashrc
```

### Other platforms (not tested)

Download the archive of your platform from the [releases page](https://github.com/ggml-org/llama.cpp/releases), extract it, and set `LLAMA_SERVER` to the path of its `llama-server` (or add its folder to your `PATH`).

| Platform                      | Archive (`llama-b13604-bin-...`)  |
| :---------------------------- | :-------------------------------- |
| Linux, AMD / Intel GPU        | `ubuntu-vulkan-x64.tar.gz`        |
| Linux, without GPU (slow !)   | `ubuntu-x64.tar.gz`               |
| Mac (Apple Silicon)           | `macos-arm64.tar.gz`              |

## 2. Install the project

### Windows

```powershell
# only if you do not have them yet, then open a new terminal
winget install --source winget Python.Python.3.12
winget install --source winget Git.Git
```

```powershell
cd $HOME
git clone https://github.com/yui-mhcp/companion.git
cd companion
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -e ".[web,image]"
```

### Linux

Create a `python 3.12` environment, e.g. with [conda / mamba](https://github.com/conda-forge/miniforge), then install the project in it :

```bash
conda create -n companion python=3.12
conda activate companion

cd ~
git clone https://github.com/yui-mhcp/companion.git
cd companion
pip install -e ".[web,image]"
```

## 3. Say hello to Rin !

On Windows, from the `companion` folder :

```powershell
.venv\Scripts\python companion.py examples\memory.yaml --user "<your name>"
```

On Linux, with your environment activated :

```bash
python companion.py examples/memory.yaml --user "<your name>"
```

Then open http://localhost:8080 and send your first message ! :yum:

**Important Note** : the models are downloaded and loaded at the **first message** (about 7 GB, only once), so be patient ! The page shows the progress : the size already downloaded and the time left, then the loading of the model. It took about 12 minutes on my Windows laptop, mostly for the download. If it is interrupted, try again : it resumes where it stopped. The next answers are much faster (about 2 seconds) ;)

While `Rin` is answering, the send button becomes a stop button : click on it to interrupt her.

Press `Ctrl+C` to stop it. Your conversations are saved in `data/rin/`, and `Rin` will still remember them at the next start :smile:

### Her avatar

`Rin` appears in 3D next to your message box. Click on her to see her buttons, or open `Avatar` in the menu at the top right :

| Presence      | Where she is  |
| :------------ | :------------ |
| Face to face  | In a large panel with her decor, beside the conversation |
| Companion     | Next to the message box (by default) |
| Medallion     | In the small picture at the top of the page |
| Hidden        | Nowhere : nothing is downloaded nor drawn |

The avatar is drawn by your browser, and does not change what she says. To start without it, remove the `bot` section of the config.

Now that everything works, it is time to [create your own companion](README.md#create-your-own-companion) !

## Update to a new version

Stop your companion (`Ctrl+C`), then update the code and its dependencies from the `companion` folder.

On Windows :

```powershell
git pull
.venv\Scripts\python -m pip install -e ".[web,image]"
```

On Linux, with your environment activated :

```bash
git pull
pip install -e ".[web,image]"
```

Your conversations and your memories are kept (they are in `data/`), and the models are not downloaded again ! :yum: If you modified the files of `examples/`, `git pull` may refuse to replace them : move your version to [a folder of your own](README.md#create-your-own-companion) first.

**From `v0.1.0`** : `Rin` gets her avatar by herself. To give one to your own companion, see [Give it a face](README.md#give-it-a-face).

## Something went wrong ?

| Problem   | Solution  |
| :-------- | :-------- |
| `llama-server not found`  | Open a new terminal after its installation. If you downloaded it by yourself, `LLAMA_SERVER` is not set in this terminal : check it with `echo $LLAMA_SERVER` (Linux) or `echo $env:LLAMA_SERVER` (Windows) |
| The answers are very slow | The model runs on the CPU : `llama-server --list-devices` must list your GPU. If not, update your driver, and with the CUDA version, check that its libraries are next to `llama-server` |
| The model does not load   | You may not have enough free VRAM : close the other programs using your GPU. You can also reduce `max_seq_len` in the config, or choose a smaller model (`path`) |
| The port is already used  | Another program (or another companion) uses it : choose another one with `--port 8090`, then open http://localhost:8090 |
| The page does not show the progress of the download   | Your version of `llama.cpp` is too old to give it : the download works anyway, but you can update it (`winget upgrade llama.cpp` on Windows) |
| `Rin` does not know my name   | Add `--user "<your name>"` to the command. If you wrote your own persona, keep the `system_format` part of `examples/persona.yaml` |
| `py` is not found (Windows)   | Open a new terminal after the installation of `python` |
| `Rin` is a still picture  | Your browser cannot draw in 3D (`WebGL`) : enable its hardware acceleration, or try another browser |
| The page does not open from my phone  | It is normal : without login, the companion only answers your own machine |

If your problem is not in this list, please [open an issue](https://github.com/yui-mhcp/companion/issues), with your platform, your GPU and the error message !
