# :yum: Security policy

This file explains how to report a security problem, and what `companion` protects you from (or not !).

## Reporting a vulnerability

**Please do not open a public issue** : it would explain the problem to everyone before it is fixed. Instead, use one of these private channels :
- **GitHub** : [report a vulnerability](https://github.com/yui-mhcp/companion/security/advisories/new) (the *Security* tab of this repository)
- **Mail** : `yui-mhcp@tutanota.com`

Describe the problem, how to reproduce it, and the version you use (`__version__.py`). Never send your real conversations : a made-up example is enough ! :smile:

This is a personal project, maintained during my free time, but the security reports come first. Once the problem is fixed, it is described in the [CHANGELOG](CHANGELOG.md), with your name if you wish.

Only the latest release receives security fixes. A problem found in one of the [other repositories](README.md#the-specialized-repositories) has to be reported here too, as they are copies of this one.

## What to know before using it

**The web page of `companion.py`**
- It has no login : whoever reaches it can read your conversations. This is why it only listens on your own machine (`127.0.0.1`), and refuses the requests coming from other websites
- Do not expose its port, neither on the internet nor through a tunnel or a reverse proxy. To reach a companion from another device, the gateway (`web/gateway.py`) requires an account and a password
- The other programs and users of your machine are trusted

**Your data**
- The conversations and the memories are stored in `data/`, and they are **not encrypted**. Protect this folder like any other private document, and do not join it to an issue

**The skills (experimental, disabled in the example configurations)**
- A skill is python code. It runs in a separate process, with a limited time and memory, and only receives the secrets it declares, but this is **not a sandbox** : it has the same access to your files and to the network as your user
- The network domains declared by a skill are informative, they are not enforced
- Read the code of a skill before using it, as you would for any program found on the internet

**The answers of the model**
- A model can be influenced by the texts it reads. Be careful when you give it access to tools that can act outside of the conversation

## What is a vulnerability ?

| Report it privately   | Open a normal [issue](https://github.com/yui-mhcp/companion/issues)   |
| :-------------------- | :-------------------- |
| Another website or machine can reach your companion   | Your companion says something wrong, or strange   |
| A message or a file makes it run unexpected code      | The installation fails, or the program crashes    |
| A skill receives a secret it did not declare          | One of the limits described above, to discuss how to improve it   |
