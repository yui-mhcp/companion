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

from utils import dedent

_default_formats    = {
    'personnality_format'   : dedent("""
        {%- if prompt_format == 'markdown' -%}
            {{- "## Personality\n\n" -}}
        {%- elif prompt_format == 'html' -%}
            {{- "<personality>\n" -}}
        {%- endif -%}

        {{- personnality -}}

        {%- if prompt_format == 'html' -%}
            {{- "\n</personality>" -}}
        {%- endif -%}
    """),
    'paragraphs_format' : dedent("""
        {%- if prompt_format == 'markdown' -%}
            {{- "## Information\n\n" -}}
        {%- elif prompt_format == 'html' -%}
            {{- "<information>\n" -}}
        {%- endif -%}

        {{- "You have access to this information to help you answer. **Use it if relevant**!" -}}

        {%- for para in paragraphs -%}
            {{- "\n\n" -}}
            {%- if loop.first -%}
                {%- set last_para = {} -%}
            {%- else -%}
                {%- set last_para = paragraphs[loop.index - 2] -%}
            {%- endif -%}

            {% if para['filename'] and para['filename'] != last_para['filename'] -%}
                {{- "- File: " + basename(para['filename']) + "\n" -}}
                {% if 'title' in para %}
                    {{- "- Title: " + para['title'] + "\n" -}}
                {%- endif -%}
            {% elif para['url'] and para['url'] != last_para['url'] -%}
                {{- "- URL: " + para['url'] + "\n" -}}
                {% if 'title' in para %}
                    {{- "- Title: " + para['title'] + "\n" -}}
                {%- endif -%}
            {%- endif -%}

            {% if 'page' in para and para['page'] != last_para['page'] -%}
                {{- "- Page #" + para['page']|string + "\n" -}}
            {%- endif -%}

            {%- if 'type' not in para -%}
                {{- para['text']|trim -}}
            {%- elif para['type'] == 'text' -%}
                {{- para['text'] | trim -}}
            {%- elif para['type'] == 'code' -%}
                {{- "```" + para["language"] + "\n" + para["text"] | trim + "\n```" -}}
            {%- elif para['type'] == 'list' -%}
                {%- for item in para['items'] -%}
                    {{- "\n- " + item|string }}
                {%- endfor -%}
            {%- elif para['type'] == 'table' -%}
                {%- for item in para['rows'] -%}
                    {{- "\n- " + item|string }}
                {%- endfor -%}
            {%- endif -%}
        {%- endfor -%}

        {%- if prompt_format == 'html' -%}
            {{- "\n</information>\n" -}}
        {%- endif -%}
    """),
    'python_tools_format'   : dedent("""
        {%- if prompt_format == 'markdown' -%}
            {{- "## Python environment\n\n" -}}
        {%- elif prompt_format == 'html' -%}
            {{- "<python>\n" -}}
        {%- endif -%}

        {{- "You can run Python code to call these functions:\n```python\n" + python_signatures + "\n```\n\n" -}}

        {{- "To run code, write it in a block:\n```python\n... # your code\n```\n" -}}
        {{- "The block is executed as soon as it is closed, and what it produces is given to you in an ```output block right after it; then go on with your answer. " -}}
        {{- "The variables are kept from one block to the next.\n" -}}
        {{- "The environment is restricted: no `import`, nor function or class definition. Only these functions and a few builtins (`len`, `str`, `sorted`, `range`, ...) are available. " -}}
        {%- if tool_profile == 'control' -%}
            {{- "The value of each expression statement is displayed, as in a console, and `print` displays its arguments; `if` and `for` are allowed." -}}
        {%- else -%}
            {{- "The value of each expression statement is displayed, as in a console." -}}
        {%- endif -%}

        {{- "\n\nIf no function is relevant, answer directly. If you are missing information to call a function, ask the user for it." -}}

        {%- if prompt_format == 'html' -%}
            {{- "\n</python>" -}}
        {%- endif -%}
    """),
    'instructions_format'   : dedent("""
        {%- if prompt_format == 'markdown' -%}
            {{- "\n\n## Instructions" -}}
        {%- elif prompt_format == 'html' -%}
            {{- "\n\n<instructions>" -}}
        {%- endif -%}

        {% for instruct in instructions %}
            {{- "\n- " + instruct -}}
        {% endfor %}

        {%- if prompt_format == 'html' -%}
            {{- "\n</instructions>" -}}
        {%- endif -%}
    """),
    # the pinned cards of the `cards` memory (`agent`, then `user`) and the index of the other cards : two
    # sections of the system prompt, frozen (byte-identical between two refreshes)
    'pinned_cards_format'   : dedent("""
        {%- if prompt_format == 'markdown' -%}
            {{- "## Your memory: you and the user\n\n" -}}
        {%- elif prompt_format == 'html' -%}
            {{- "<permanent_memory>\n" -}}
        {%- endif -%}

        {{- "What you durably know about yourself and the user (your permanent memory cards, updated over your conversations):\n\n" -}}
        {{- pinned_cards[0]['text']|trim -}}
        {%- if pinned_cards[0]['priority'] -%}
            {{- '\n\nThese cards are kept up to date; "(before: …)" marks a past state in them. If a memory contradicts them, the card is what counts.' -}}
        {%- endif -%}

        {%- if prompt_format == 'html' -%}
            {{- "\n</permanent_memory>" -}}
        {%- endif -%}
    """),
    'memory_index_format'   : dedent("""
        {%- if prompt_format == 'markdown' -%}
            {{- "## Index of your memory\n\n" -}}
        {%- elif prompt_format == 'html' -%}
            {{- "<memory_index>\n" -}}
        {%- endif -%}

        {{- "The other cards of your memory, drawn from your past conversations (one line per card: its name — what it tells). " -}}
        {%- if memory_index[0]['compact'] -%}
            {{- "When the name of a card already says its subject, it is only named, next to others on the same line. " -}}
        {%- endif -%}
        {{- "Under the name of a permanent card, its detailed cards." -}}
        {%- if memory_index[0]['read'] -%}
            {{- " You only see their description here, not their content: as soon as your answer depends on a detail of one of these cards (a name, a date, a number, an opinion…), first call the `read` tool with its name; if the information is not there, simply say that you don't know." -}}
        {%- endif -%}
        {{- "\n\n" + memory_index[0]['text']|trim -}}

        {%- if prompt_format == 'html' -%}
            {{- "\n</memory_index>" -}}
        {%- endif -%}
    """),
    # the summaries of the folded part of the session (`SummaryMemory`), after the ones of the end of
    # the previous session (`carried`) then the ones of the other conversations since (`elsewhere`, with
    # their `source`) and, in an inner conversation, the ones of the conversation it was opened from (`parent`), a
    # section of the system prompt : absolute times only, so that it stays byte-identical between two folds
    'summaries_format'  : dedent("""
        {%- set previous  = summaries | selectattr('carried') | list -%}
        {%- set elsewhere = summaries | selectattr('elsewhere') | list -%}
        {%- set parent    = summaries | selectattr('parent') | list -%}
        {%- set current   = summaries | rejectattr('carried') | rejectattr('elsewhere') | rejectattr('parent') | list -%}
        {%- set earlier   = previous or elsewhere or parent -%}
        {%- if prompt_format == 'markdown' -%}
            {{- ("## Earlier" if earlier else "## Earlier in this session") + "\n\n" -}}
        {%- elif prompt_format == 'html' -%}
            {{- ("<earlier>" if earlier else "<earlier_in_session>") + "\n" -}}
        {%- endif -%}

        {%- if previous -%}
            {{- "Summary of the end of your previous conversation:" -}}
            {%- for summary in previous -%}
                {{- "\n- [" + timestamp_to_str(summary['t_start']) + " → " + timestamp_to_str(summary['t_end']) + "] " + summary['text']|trim -}}
            {%- endfor -%}
        {%- endif -%}
        {%- if elsewhere -%}
            {{- ("\n\nSince then, in other conversations the people here are also part of (the end of each):" if previous else "Recently, in other conversations the people here are also part of (the end of each):") -}}
            {%- for summary in elsewhere -%}
                {%- set source = summary['source'] -%}
                {{- "\n- [" + timestamp_to_str(summary['t_start']) + " → " + timestamp_to_str(summary['t_end']) + "] " + ("Room" if source['kind'] == 'group' else "Conversation") -}}
                {%- if source['handle'] -%}
                    {{- " #" + source['handle'] -}}
                {%- endif -%}
                {%- if source['names'] -%}
                    {{- " with " + source['names'] | join(", ") -}}
                    {%- if source['more'] -%}
                        {{- " and " + source['more'] | string + (" others" if source['more'] > 1 else " other") -}}
                    {%- endif -%}
                {%- endif -%}
                {%- if source['description'] -%}
                    {{- " (" + source['description'] | trim + ")" -}}
                {%- endif -%}
                {{- ": " + summary['text']|trim -}}
            {%- endfor -%}
        {%- endif -%}
        {%- if parent -%}
            {{- ("\n\n" if previous or elsewhere else "") + "Before this thread, in the conversation it was opened from:" -}}
            {%- for summary in parent -%}
                {{- "\n- [" + timestamp_to_str(summary['t_start']) + " → " + timestamp_to_str(summary['t_end']) + "] " + summary['text']|trim -}}
            {%- endfor -%}
        {%- endif -%}
        {%- if current -%}
            {{- ("\n\n" if earlier else "") + "Summary of the earlier exchanges of this session (the most recent ones are in the history below):" -}}
            {%- for summary in current -%}
                {{- "\n- [" + timestamp_to_str(summary['t_start']) + " → " + timestamp_to_str(summary['t_end']) + "] " + summary['text']|trim -}}
            {%- endfor -%}
        {%- endif -%}

        {%- if prompt_format == 'html' -%}
            {{- "\n" + ("</earlier>" if earlier else "</earlier_in_session>") -}}
        {%- endif -%}
    """),
    # the date and time of the turn (`now`, in the time zone of the agent) : an opt-in section (`current_time` in
    # `prompt_order` / `last_message_order`), which changes every turn
    'current_time_format'   : dedent("""
        {%- if prompt_format == 'markdown' -%}
            {{- "## Date and time\n\n" -}}
        {%- elif prompt_format == 'html' -%}
            {{- "<date_time>\n" -}}
        {%- endif -%}

        {{- "Current date and time: " + format_datetime(current_time, 'en') + "." -}}

        {%- if prompt_format == 'html' -%}
            {{- "\n</date_time>" -}}
        {%- endif -%}
    """),
    'history_prefix' : dedent("""
        {%- if prompt_format == 'markdown' -%}
            {{- "## Conversation History\n\n" -}}
        {%- elif prompt_format == 'html' -%}
            {{- "<conversation>\n" -}}
        {%- endif -%}
        {{- "You have access to the latest messages from the conversation. Use them to contextualize your response and reasoning.\n" -}}
    """),
    # a user message of a room (`is_group`) opens with the name of its author
    'message_format'    : dedent("""
        {%- if is_group and message['role'] == 'user' and message.get('user') -%}
            {{- message.get('user') + ": " -}}
        {%- endif -%}

        {%- if text is string -%}
            {{- text -}}
        {%- endif -%}
    """),
    # the blocks of each turn (working memory, agenda, card excerpts, memories) : rendered at the start of the last
    # message (`last_message_order`, the default) or as sections of the system prompt (`prompt_order`) —
    # `in_last_message` tells where (the message they relate to : "this message" / "the user's last message")
    # and `before_message` marks the last block of the last message, right before its text
    'working_memory_format'   : dedent("""
        {%- if working_memory -%}
            {%- if prompt_format == 'markdown' -%}
                {{- "## To keep in mind (this session)\n\n" -}}
            {%- elif prompt_format == 'html' -%}
                {{- "<keep_in_mind>\n" -}}
            {%- else -%}
                {{- "To keep in mind (this session):\n" -}}
            {%- endif -%}
            {{- "Earlier messages of this session, which the user asked you to keep in mind. You have already answered them: do not answer them again. Use them only if their " + ("new" if in_last_message else "latest") + " message relates to them." -}}
            {%- for item in working_memory -%}
                {%- if item.role == 'assistant' -%}
                    {{- "\n  (your answer: " + item.text|trim|replace("\n", "\n  ") + ")" -}}
                {%- else -%}
                    {{- "\n- " + (item.user + ": " if is_group and item.user else "") + "“" + item.text|trim|replace("\n", "\n  ") + "”" -}}
                {%- endif -%}
            {%- endfor -%}
            {%- if prompt_format == 'html' -%}
                {{- "\n</keep_in_mind>" -}}
            {%- endif -%}
            {%- if before_message -%}
                {{- "\n\nTheir new message:" -}}
            {%- endif -%}
        {%- endif -%}
    """),
    # the current state of the conversation (`StateMemory`) : one line per slot, with its age, already rendered
    'state_format'   : dedent("""
        {%- if state -%}
            {%- if prompt_format == 'markdown' -%}
                {{- "## Current situation\n\n" -}}
            {%- elif prompt_format == 'html' -%}
                {{- "<situation>\n" -}}
            {%- else -%}
                {{- "Current situation:\n" -}}
            {%- endif -%}
            {{- "Where you stand right now, from your latest exchanges, with the age of each piece of information. It is the background of the conversation: take it into account without bringing it up in every message. An old piece of information may no longer be true. If the recent conversation contradicts it, the conversation is right.\n" -}}
            {{- state[0]['text']|trim -}}
            {%- if prompt_format == 'html' -%}
                {{- "\n</situation>" -}}
            {%- endif -%}
        {%- endif -%}
    """),
    # what the tool of an inner conversation shows of it now (`InnerTool.agent_view`, e.g. a board) : already rendered
    'agent_view_format'      : dedent("""
        {%- if agent_view -%}
            {%- if prompt_format == 'markdown' -%}
                {{- "## The thread right now\n\n" -}}
            {%- elif prompt_format == 'html' -%}
                {{- "<thread>\n" -}}
            {%- else -%}
                {{- "The thread right now:\n" -}}
            {%- endif -%}
            {{- "What the thread you are in shows, up to date at this message. It changes with your exchanges and your calls.\n" -}}
            {{- agent_view|trim -}}
            {%- if prompt_format == 'html' -%}
                {{- "\n</thread>" -}}
            {%- endif -%}
        {%- endif -%}
    """),
    'agenda_format'   : dedent("""
        {%- if agenda -%}
            {%- if prompt_format == 'markdown' -%}
                {{- "## Agenda\n\n" -}}
            {%- elif prompt_format == 'html' -%}
                {{- "<agenda>\n" -}}
            {%- else -%}
                {{- "Agenda:\n" -}}
            {%- endif -%}
            {{- "Today: " + agenda[0]['today'] + ". The planned events of your agenda around today (mention them when useful, without reciting them):\n" -}}
            {{- agenda[0]['text']|trim -}}
            {%- if prompt_format == 'html' -%}
                {{- "\n</agenda>" -}}
            {%- endif -%}
        {%- endif -%}
    """),
    'cards_format'   : dedent("""
        {%- if cards -%}
            {%- if prompt_format == 'markdown' -%}
                {{- "## Cards of your memory\n\n" -}}
            {%- elif prompt_format == 'html' -%}
                {{- "<cards>\n" -}}
            {%- else -%}
                {{- "Cards of your memory:\n" -}}
            {%- endif -%}
            {{- "Excerpts of the cards of your memory that seem to relate to " + ("this message" if in_last_message else "the user's last message") + " (already read for you). Rely on them when they are relevant, ignore them otherwise." -}}
            {%- for item in cards -%}
                {{- "\n\n" + item['text']|trim -}}
            {%- endfor -%}
            {%- if prompt_format == 'html' -%}
                {{- "\n</cards>" -}}
            {%- endif -%}
        {%- endif -%}
    """),
    'episodic_format'   : dedent("""
        {%- if episodic -%}
            {%- if prompt_format == 'markdown' -%}
                {{- "## Memories\n\n" -}}
            {%- elif prompt_format == 'html' -%}
                {{- "<memories>\n" -}}
            {%- else -%}
                {{- "Memories:\n" -}}
            {%- endif -%}
            {{- "Excerpts of your past exchanges that may relate to " + ("this message" if in_last_message else "the user's last message") + ". Rely on them when they are relevant, ignore them otherwise." -}}
            {%- for item in episodic -%}
                {{- "\n- [" + timestamp_to_str(item['t_start']) + ", " + relative_time(item['t_start'], now, 'en') + "] " -}}
                {%- if item['kind'] == 'summary' -%}
                    {{- item['text']|trim -}}
                {%- else -%}
                    {{- (item['user'] or 'User') + ": " + item['user_text']|trim -}}
                    {%- if item['answer_text'] -%}
                        {{- "\n  (your answer: " + item['answer_text']|trim + ")" -}}
                    {%- endif -%}
                {%- endif -%}
            {%- endfor -%}
            {%- if prompt_format == 'html' -%}
                {{- "\n</memories>" -}}
            {%- endif -%}
        {%- endif -%}
    """),
    'last_message_format'   : dedent("""
        {%- if messages and messages|length > 2 and prompt_format == 'html'  -%}
            {{- "\n</conversation>\n\n" -}}
        {%- endif -%}

        {%- if paragraphs and paragraphs_in_last_message -%}
            {{- paragraphs + "\n\n" -}}
        {% endif %}

        {%- if instructions and instruct_in_last_message -%}
            {{- instructions + "\n\n" -}}
        {%- endif -%}

        {{- last_message_sections -}}

        {%- if text is string -%}
            {{- text -}}
        {%- endif -%}
    """)


}

prompts_default    = {
    ** _default_formats,

    'system'    : (
        "You are an AI assistant. You must respond to user requests as best as possible."
    )
}

prompts_expert   = {
    'personnality' : (
        "You are an expert in {domain} with the following background: {background}\n\n",
        "Answer the questions you are asked as best as possible."
    )
}

prompts_rag    = {
    'prefix'    : dedent("""
        {{- "\n\nAnswer ONLY based on the provided information!\n" -}}

        {% if add_source %}
            {{- "The answer must explicitly mention the sources, for example by starting with `as mentioned in ...`, or `According to ...`." -}}
        {% endif %}

        {{- "If no information is relevant, ask the user for more details.\nIf the question is not related to the information, do not answer.\n" -}}
    """)
}


prompts_translate    = {
    'prefix'    : dedent("""
        {%- if not target_lang -%}
            {% set target_lang = 'French' %}
        {%- endif -%}

        {{- "Translate this text into " + target_lang + ":\n\n" -}}
    """),
    'answer_start'  : 'The translation is:\n\n',
}

prompts_reformulate  = {
    'prefix'    : 'Rewrite this text **without explaining the changes** by improving the style, grammar, and fluency:\n\n'
}

prompts_describe  = {
    'prefix'    : 'Describe in general terms the content of this text:\n\n'
}

prompts_summarize  = {
    'prefix'    : 'Write a summary of this text keeping the important information:\n\n'
}

prompts_extract_entities  = {
    'format'    : dedent("""
        {{- text -}}

        {{- "\nBased on the provided text, find the requested information and make a clear and concise summary in JSON format. If any information is missing, put `null`.\n\n" }}

        {{- "Here is the information to extract:\n```json\n{\n" -}}
        {%- for key, value in entities.items() -%}
            {{- "    '" + key + "': # " + value + "\n" -}}
        {%- endfor -%}
        {{- "}\n```\n" -}}
        {{- "Answer using the same JSON format, and use the same entry names." -}}
    """),
    'answer_start'  : "Here is the requested information:\n\n```json\n",
    'stop_condition'    : lambda text: text.rstrip().endswith('```')
}
