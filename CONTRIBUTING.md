# :yum: Contributing to companion

Thank you for your interest in this project ! Every contribution is welcome, whatever its size : you do not have to be an expert, nor to write code :smile:

## How can I help ?

- **Try it, and tell me how it went** : open an [installation report](https://github.com/yui-mhcp/companion/issues/new/choose), even if everything worked. It is one of the most useful contributions today, as the project has only been tested on Linux and on Windows 10, with NVIDIA GPUs
- **Report a bug** : describe what you did, what you expected and what happened, with the error message if there is one
- **Suggest an idea** : explain what you would like to do with your companion, rather than how to code it
- **Improve the documentation or the translations** : if something was not clear for you, it is not clear for others either !
- **Write code** : a bug fix, a new tool, a new runtime, a whole new feature... You can directly open a pull request. For a big change, you may open an issue first, to check that nobody is already working on it, but this is not mandatory

The issues and the pull requests are public : please remove your name, your paths and your conversations from what you paste. For a security problem, follow [SECURITY.md](SECURITY.md) instead of opening an issue.

This is a personal project, maintained during my free time, so the answers may take some days. Thank you for your patience !

## Setup

```bash
git clone https://github.com/<your account>/companion.git   # your fork
cd companion
pip install -e ".[web,image,dev]"

pytest tests/bots     # neither a GPU nor a model is required
```

See the [Testing](README.md#testing) section of the README for the other options.

## Pull requests

1. Fork the repository, and create your branch from `main`
2. Make your changes, one topic per pull request : small ones are reviewed much faster !
3. Add or update the tests of what you changed (`tests/` mirrors the code), and run them
4. Update the documentation if needed
5. Open the pull request, and describe what it changes, why, and how you tested it
6. Sign the CLA (see [below](#contributor-license-agreement)) : a bot gives you the link in your first pull request

Once accepted, your pull request is merged here, under your name. This repository is the main one : I then add your changes to my development version, and to the [specialized repositories](README.md#the-specialized-repositories) at the next release. These ones are read-only copies, so please open your pull requests here.

### Code style

- Follow the style of the file you modify, even when it is unusual (e.g. the spaces in `f(x, axis = -1)`)
- Keep the functions focused, with meaningful names, and a docstring for the public ones
- Import the heavy or optional dependencies only where they are used : the LLM must run without `keras`, `torch` nor `tensorflow`
- Only use fictional names in the tests and the examples : the current ones come from the Ghibli movies (`Anna`, `Totoro`, ...) :yum:

### Contributions written with an AI

They are welcome, this project uses some too ! But you are the author of your pull request, so :
- Say it in the description, with the tool you used
- Read and understand all the code you submit : you must be able to explain it during the review
- Test it yourself, on your machine

A pull request that has clearly not been read nor tested will be closed without a detailed review.

## Contributor License Agreement

The code is published under the [AGPL-3.0](LICENCE) licence, and the contributions require signing the [Contributor License Agreement](https://cla-assistant.io/yui-mhcp/companion) (CLA). In short :
- You keep all the rights on your contribution, and you can reuse it wherever you want
- You allow me to use it, modify it, and publish it under other licences, open-source or not
- You confirm that you have the right to share this code

This is only a summary, please read the complete text before signing it. If you do not want to sign it, you can still help with issues, ideas and installation reports !

## Code of Conduct

Please respect the following guidelines, to keep the project safe and pleasant for everyone !

**Expected behavior**
- Be respectful and inclusive, and open to different viewpoints and experiences
- Give constructive feedback, and accept it from others
- Focus on what is best for the community and the project

**Unacceptable behavior**
- Sexualized language or imagery
- Trolling, insults, personal or political attacks
- Public or private harassment
- Publishing private information about someone without their explicit permission
- Any other conduct which could reasonably be considered inappropriate

If something goes wrong, write to `yui-mhcp@tutanota.com`. I may edit or remove a message, or block an account, that does not respect these rules.

## Getting help

If you have a question, open an issue or send me a message, there is no bad question ! :smile:

---

Thank you for helping to make this project better ! :yum:
