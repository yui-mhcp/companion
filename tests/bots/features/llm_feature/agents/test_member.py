# Copyright (C) 2025-now yui-mhcp project author. All rights reserved.
# Licenced under the Affero GPL v3 Licence (the "Licence").
# you may not use this file except in compliance with the License.
# See the "LICENCE" file at the root of the directory for the licence information.
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

""" ``PromptedMember``, an agent of the model in the inner conversations, prompted by the bot — on a fake Claude Code
CLI (never Claude Code) : its first run (the copies, a run of an opening, its role), its next runs (the buffer), a
reopening, what it says, its journal, a failed run, its budget, its run killed by its stop, what it does, the events of
the journal in its buffer, the resources of its tool, the refusal of its agent ; the members of a configuration (the
kwargs of the member and of its agent). """

import os
import json
import asyncio
import textwrap

from types import SimpleNamespace

import pytest

from bots.features.llm_feature.agents import PromptedMember, agent_factories, load_spec
from models.nlu.agents import STATE_FILE, ClaudeCodeAgent
from tests.models.nlu.agents._helpers import argument, cli_calls, fake_cli

@pytest.fixture
def cli(tmp_path):
    return fake_cli(tmp_path / 'cli')

_calls = cli_calls

class _Conversations:
    def __init__(self):
        self.llm  = SimpleNamespace(config = {'agent' : 'Totoro', 'user' : 'Howl'}, agent_dir = None)
        self.said = []
        self.activities = []
        self.bot  = SimpleNamespace(schedule = lambda coro: asyncio.ensure_future(coro), lang = 'fr')

    async def agent_says(self, member, text, *, answer = None):
        self.said.append((text, answer))

    async def agent_activity(self, member, action = None, target = None):
        self.activities.append((action, target, member.busy))

def _member(tmp_path, cli, agent = None, ** kwargs):
    agent  = ClaudeCodeAgent(
        binary = str(cli / 'claude'), config_dir = str(tmp_path / 'config'), token_env = 'FAKE_TOKEN', ** (agent or {})
    )
    member = PromptedMember(
        'agent:claude', agent, name = 'Claude', ** {
            'role' : 'Tu aides {{ agent }}. Le skill : {{ name or "à nommer" }}.',
            'first_message' : '{% for m in copies %}{{ m.author }} : {{ m.text }}\n{% endfor %}Propose un plan.',
            ** kwargs
        }
    )
    member.conversations = _Conversations()
    member.view = {'inner' : 'create_skill-1', 'name' : None}
    member.workspace = str(tmp_path / 'beta' / 'w1')
    member.directory = str(tmp_path / 'inner' / 'agents' / 'claude')
    assert member.agent.directory == member.directory
    member._copies = lambda last = False: [{'author' : 'Howl', 'text' : 'Reprenons.' if last else 'Apprends la météo.'}]
    return member

def _event(text, user = 'Howl', exchange_id = 'e1'):
    return SimpleNamespace(text = text, user = user, exchange_id = exchange_id)

async def _settle():
    for _ in range(50): await asyncio.sleep(0.01)


def test_the_first_run_proposes_a_plan(tmp_path, cli, monkeypatch):
    monkeypatch.setenv('FAKE_TOKEN', 'secret')
    member = _member(tmp_path, cli)

    async def main():
        await member.start(member.view)
        await _settle()

    asyncio.run(main())
    call = _calls(cli)[0]
    args = call['args']
    assert args[args.index('-p') + 1] == 'Howl : Apprends la météo.\nPropose un plan.'
    assert args[args.index('--permission-mode') + 1] == 'plan' and '--session-id' in args and '--resume' not in args
    assert args[args.index('--append-system-prompt') + 1] == 'Tu aides Totoro. Le skill : à nommer.'
    assert call['cwd'] == member.workspace and call['env']['FAKE_TOKEN'] == 'secret'

    assert member.conversations.said == [('Plan : Open-Meteo.', None)]
    run = member.agent.runs()[0]
    assert run['first'] and run['answered'] == [] and run['buffered'] == 0 and 'secret' not in json.dumps(run)
    state = json.loads((tmp_path / 'inner' / 'agents' / 'claude' / STATE_FILE).read_text())
    assert state['session_id'] == run['session_id']

def test_a_restart_runs_nothing(tmp_path, cli):
    member = _member(tmp_path, cli)
    asyncio.run(member.start(member.view, restarted = True))
    assert _calls(cli) == []

def test_a_reopening_resumes_its_session_with_a_plan(tmp_path, cli):
    member = _member(
        tmp_path, cli,
        reopen_message = '{{ previous.status }} ({{ previous.reason }}). {% for m in copies %}{{ m.author }} : {{ m.text }}{% endfor %}'
    )
    member.view = {** member.view, 'call_id' : 'call_1'}

    async def main():
        await member.start(member.view)
        await _settle()
        # the bot starts again : nothing runs
        await member.start(member.view, restarted = True)
        await _settle()
        assert len(_calls(cli)) == 1
        # the same opening started again runs nothing either
        await member.start(member.view)
        await _settle()
        assert len(_calls(cli)) == 1
        # opened again by another call : its session resumed with the message of a reopening
        member.view = {** member.view, 'call_id' : 'call_2', 'events' : [
            {'event' : 'open', 'status' : 'open'}, {'event' : 'interrupt', 'status' : 'interrupted', 'reason' : 'Demain.'},
            {'event' : 'open', 'status' : 'open'}
        ]}
        await member.start(member.view)
        await _settle()

    asyncio.run(main())
    calls = _calls(cli)
    assert len(calls) == 2
    args  = calls[1]['args']
    assert args[args.index('-p') + 1] == 'interrupted (Demain.). Howl : Reprenons.'
    assert args[args.index('--permission-mode') + 1] == 'plan'
    assert args[args.index('--resume') + 1] == member.agent.runs()[0]['session_id']
    assert member.agent.runs()[1]['reopened'] and member.agent.state['call_id'] == 'call_2'
    # the next runs answer the buffer again
    assert member._previous() == {'status' : 'interrupted', 'reason' : 'Demain.'}

def test_the_next_runs_answer_the_buffer(tmp_path, cli):
    member = _member(tmp_path, cli)

    async def main():
        await member.start(member.view)
        await _settle()
        await member.deliver(_event('Totoro : je préfère Open-Meteo.', user = 'Totoro'))
        assert len(_calls(cli)) == 1
        await member.deliver(_event('Claude, vas-y.', exchange_id = 'e2'), addressed = True)

    asyncio.run(main())
    args = _calls(cli)[1]['args']
    prompt = args[args.index('-p') + 1]
    assert prompt.startswith('Depuis ton dernier message :') and 'Totoro : Totoro : je préfère' in prompt
    assert prompt.endswith('Howl : Claude, vas-y.')
    assert args[args.index('--permission-mode') + 1] == 'acceptEdits'
    assert args[args.index('--resume') + 1] == member.agent.runs()[0]['session_id']
    assert member.agent.runs()[1]['answered'] == ['e1', 'e2'] and member.agent.runs()[1]['buffered'] == 2

def test_a_failed_run_is_heard(tmp_path, cli):
    (cli / 'mode').write_text('fail')
    member = _member(tmp_path, cli)

    async def main():
        await member.start(member.view)
        await _settle()

    asyncio.run(main())
    (text, answer), = member.conversations.said
    assert answer is False and 'API error' in text
    assert member.agent.runs()[0]['exit_code'] == 1

def test_a_first_run_that_started_no_session_is_a_first_run_again(tmp_path, cli):
    """ The CLI failed before its session started (no `system / init`) : its id is forgotten, the next run gives one
        again with the first message, never `--resume` """
    (cli / 'mode').write_text('noinit')
    member = _member(tmp_path, cli)

    async def main():
        await member.start(member.view)
        await _settle()
        assert member.agent.session_id is None
        (cli / 'mode').write_text('ok')
        await member.deliver(_event('Claude, tu es là ?'), addressed = True)

    asyncio.run(main())
    first, second = [call['args'] for call in _calls(cli)]
    assert '--session-id' in first and '--session-id' in second and '--resume' not in second
    assert second[second.index('--session-id') + 1] != first[first.index('--session-id') + 1]
    assert second[second.index('-p') + 1].endswith('Propose un plan.') and member.agent.session_id
    assert 'not logged in' in member.conversations.said[0][0]

def test_the_budget_stops_the_runs(tmp_path, cli):
    member = _member(tmp_path, cli, budget = {'runs' : 1})

    async def main():
        await member.start(member.view)
        await _settle()
        await member.deliver(_event('Claude, encore.'), addressed = True)
        await member.deliver(_event('Claude, encore ?'), addressed = True)

    asyncio.run(main())
    assert len(_calls(cli)) == 1 and len(member.agent.runs()) == 1
    notices = [text for text, answer in member.conversations.said if answer is False]
    assert len(notices) == 1 and '1 runs' in notices[0]

def test_the_budget_of_the_policy(tmp_path, cli):
    member = _member(tmp_path, cli)
    member.view['budget'] = {'cost_usd' : 0.4}
    asyncio.run(member._run(first = True))
    asyncio.run(member.deliver(_event('Claude ?'), addressed = True))
    assert len(_calls(cli)) == 1

def test_the_stop_kills_its_run(tmp_path, cli):
    (cli / 'mode').write_text('sleep')
    member = _member(tmp_path, cli)

    async def main():
        task = asyncio.ensure_future(member._run(first = True))
        for _ in range(200):
            await asyncio.sleep(0.01)
            if member.agent._process is not None and _calls(cli): break
        await member.stop('abandoned')
        return await task

    record = asyncio.run(main())
    assert record['killed'] and member.conversations.said == []

def test_the_agents_of_a_configuration(tmp_path):
    """ A spec : the kwargs of the member, the others of a new agent of the class of its adapter """
    spec = tmp_path / 'agent.yaml'
    spec.write_text(textwrap.dedent('''
        adapter: claude
        name: Claude
        lang: en
        max_turns: 5
    '''))
    assert load_spec(str(spec)) == {'adapter' : 'claude', 'name' : 'Claude', 'lang' : 'en', 'max_turns' : 5}
    factories = agent_factories({'agent:claude' : str(spec), 'agent:other' : lambda agent_id: agent_id})
    member = factories['agent:claude']('agent:claude')
    assert isinstance(member, PromptedMember) and member.id == 'agent:claude' and member.name == 'Claude'
    assert isinstance(member.agent, ClaudeCodeAgent) and member.agent.max_turns == 5 and member.lang == 'en'
    assert factories['agent:claude']('agent:claude').agent is not member.agent
    with pytest.raises(TypeError):
        agent_factories({'agent:x' : {'adapter' : 'claude', 'unknown' : 1}})['agent:x']('agent:x')
    assert factories['agent:other']('x') == 'x' and agent_factories(None) is None
    with pytest.raises(ValueError):
        agent_factories({'agent:x' : {'adapter' : 'nope'}})

def test_a_run_tells_what_it_does(tmp_path, cli):
    """ Its activity during a run (busy) : it thinks, then each tool of the stream, then nothing """
    member = _member(tmp_path, cli)

    async def main():
        await member.start(member.view)
        await _settle()

    asyncio.run(main())
    activities = member.conversations.activities
    assert [a[:2] for a in activities] == [('think', None), ('edit', 'skill.py'), (None, None)]
    assert all(busy for _, _, busy in activities) and not member.busy


def test_the_events_of_the_journal_join_its_buffer(tmp_path, cli):
    """ A refusal with its reason, and the edits of an approver with their differences : in its next prompt, never a
        run by themselves """
    member = _member(tmp_path, cli)
    member.agent.state = {'session_id' : 's1'}

    async def main():
        await member.on_event({
            'event' : 'refuse_close', 'by' : 'howl', 'by_name' : 'Howl', 'reason' : 'les jours en français',
            'edits' : {'SKILL.md' : '-a\n+b\n'}, 'edited_by' : 'howl', 'edited_by_name' : 'Howl'
        })
        await member.on_event({'event' : 'delivery_failed', 'by' : None, 'reason' : 'les tests échouent'})
        await _settle()
        assert _calls(cli) == []
        await member.deliver(_event('Claude, tu peux corriger ?'), addressed = True)
        await _settle()

    asyncio.run(main())
    prompt = _calls(cli)[-1]['args'][1]
    assert 'Howl : [a modifié `SKILL.md` :]' in prompt and '+b' in prompt
    assert 'Howl : [demande des retouches : les jours en français]' in prompt
    assert 'Atelier : [La livraison a échoué : les tests échouent]' in prompt
    assert prompt.index('les tests échouent') < prompt.index('tu peux corriger')


def test_the_resources_of_its_tool(tmp_path, cli):
    """ What the tool gives it (`resources` of its view) : the settings of its repository, its folders first on its
        `PATH`, the variable `repository` of its texts — its view read again before a run while they are unknown """
    repository = tmp_path / 'repo'
    (repository / '.claude').mkdir(parents = True)
    (repository / '.claude' / 'settings.json').write_text('{}')
    member = _member(
        tmp_path, cli, agent = {'require_settings' : True, 'path' : ['/mine']}, role = 'Lis {{ repository }}/CLAUDE.md.'
    )
    refreshed = []

    async def refresh_member(agent):
        refreshed.append(agent)
        agent.view = {** agent.view, 'resources' : {'repository' : str(repository), 'path' : ['/env/bin']}}

    member.conversations.refresh_member = refresh_member

    async def main():
        await member.start(member.view)
        await _settle()

    asyncio.run(main())
    call = _calls(cli)[0]
    args = call['args']
    assert refreshed == [member]
    assert args[args.index('--settings') + 1] == str(repository / '.claude' / 'settings.json')
    assert args[args.index('--append-system-prompt') + 1] == 'Lis {}/CLAUDE.md.'.format(repository)
    assert call['env']['PATH'].split(os.pathsep)[: 2] == ['/env/bin', '/mine']

def test_no_run_without_its_required_settings(tmp_path, cli):
    """ Fail-closed : the refusal of its agent (`require_settings`, a repository without settings) is no run, said once
        (heard) """
    member = _member(tmp_path, cli, agent = {'require_settings' : True})
    member.view = {** member.view, 'resources' : {'repository' : str(tmp_path / 'empty'), 'path' : []}}

    async def main():
        await member.start(member.view)
        await _settle()
        await member.deliver(_event('Claude, tu es là ?'), addressed = True)

    asyncio.run(main())
    assert _calls(cli) == [] and member.agent.runs() == []
    (text, answer), = member.conversations.said
    assert answer is False and 'no settings' in text

def test_its_texts_follow_the_language_of_the_bot(tmp_path, cli):
    event = {'event' : 'delivery_failed', 'by' : None, 'reason' : 'x'}
    heard = {}
    for lang in ('fr', 'en', 'xx'):
        member = _member(tmp_path, cli)
        member.conversations.bot.lang = lang
        asyncio.run(member.on_event(event))
        heard[lang] = member._buffer[0]
    # English for a language without texts
    assert heard['fr'] != heard['en'] == heard['xx']
    # its own language first
    member = _member(tmp_path, cli, lang = 'fr')
    member.conversations.bot.lang = 'en'
    asyncio.run(member.on_event(event))
    assert member._buffer[0] == heard['fr']
