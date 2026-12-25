# The base skills

A **source of skills** (`SKILL.md`, `skill.py`, `test_skill.py`, one folder per skill) : the skills the engine offers to
any agent. They are launched by the runner of the skills (`models/nlu/tools/skills/runner.py`) in a process of their
own, with the secrets their source allows : never imported, hence no `__init__.py` here.

The format of a skill, its tests and its permissions : `models/nlu/tools/skills/manifest.py`. A skill reads (a
service, a computation) ; it never writes in the name of the agent (publishing, sending) : that goes through a tool of
`capabilities/tools/` whose inner conversation its policy approves.
