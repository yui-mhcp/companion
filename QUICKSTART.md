# :yum: Quickstart guide

This guide is the simplest way to talk to your own companion : `python`, [llama.cpp](https://github.com/ggml-org/llama.cpp), and that's it ! You need neither the CUDA toolkit, `torch`, `tensorflow` nor `TensorRT-LLM`. For these ones, see the [complete installation guide](INSTALLATION.md).

**What you need** :
- `python 3.12` and `git`
- About 9 GB of free VRAM, and 15 GB of free disk space
- An up-to-date GPU driver

This guide has been tested on **Linux (Debian 13) with an NVIDIA GPU**, in 2026-12. The other platforms are supported by `llama.cpp`, but have not been tested with this project : feel free to [open an issue](https://github.com/yui-mhcp/companion/issues) to tell me if it works for you ! :smile:

## 1. Install llama.cpp

`llama.cpp` runs the models, through its `llama-server` program. You do not have to compile it, simply download it from the [releases page](https://github.com/ggml-org/llama.cpp/releases).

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

Download the archive of your platform, extract it, and set `LLAMA_SERVER` to the path of its `llama-server` (or add its folder to your `PATH`).

| Platform                      | Archive (`llama-b13604-bin-...`)  |
| :---------------------------- | :-------------------------------- |
| Linux, AMD / Intel GPU        | `ubuntu-vulkan-x64.tar.gz`        |
| Linux, without GPU (slow !)   | `ubuntu-x64.tar.gz`               |
| Mac (Apple Silicon)           | `macos-arm64.tar.gz`              |
| Windows, NVIDIA GPU           | `win-cuda-13.5-x64.zip` + the libraries of `cudart-llama-bin-win-cuda-13.5-x64.zip`, in the same folder |
| Windows, AMD / Intel GPU      | `win-vulkan-x64.zip`              |

## 2. Install the project

Create a `python 3.12` environment, e.g. with [conda / mamba](https://github.com/conda-forge/miniforge) :

```bash
conda create -n companion python=3.12
conda activate companion
```

Then install the project in it :

```bash
cd ~
git clone https://github.com/yui-mhcp/companion.git
cd companion
pip install -e ".[web,image]"
```

## 3. Say hello to Rin !

```bash
python companion.py examples/memory.yaml --user <your name>
```

Then open http://localhost:8080 and send your first message ! :yum:

**Important Note** : the models are downloaded and loaded at the **first message** (about 7 GB, only once), so be patient, and wait for the answer : a new message interrupts the current one ! The next answers are much faster ;)

Press `Ctrl+C` to stop it. Your conversations are saved in `data/rin/`, and `Rin` will still remember them at the next start :smile:

Now that everything works, it is time to [create your own companion](README.md#create-your-own-companion) !

## Something went wrong ?

| Problem   | Solution  |
| :-------- | :-------- |
| `llama-server not found`  | `LLAMA_SERVER` is not set in this terminal : check it with `echo $LLAMA_SERVER` |
| The answers are very slow | The model runs on the CPU : `$LLAMA_SERVER --list-devices` must list your GPU. If not, check that the CUDA libraries are next to `llama-server`, and update your driver |
| The model does not load   | You may not have enough free VRAM : close the other programs using your GPU. You can also reduce `max_seq_len` in the config, or choose a smaller model (`path`) |
| The port is already used  | Choose another one : `--port 8090` |
| The page does not open from my phone  | It is normal : without login, the companion only answers your own machine |

If your problem is not in this list, please [open an issue](https://github.com/yui-mhcp/companion/issues), with your platform, your GPU and the error message !
