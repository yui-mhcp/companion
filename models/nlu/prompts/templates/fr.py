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
            {{- "## Personnalité\n\n" -}}
        {%- elif prompt_format == 'html' -%}
            {{- "<personnalité>\n" -}}
        {%- endif -%}

        {{- personnality -}}

        {%- if prompt_format == 'html' -%}
            {{- "\n</personnalité>" -}}
        {%- endif -%}
    """),
    'paragraphs_format' : dedent("""
        {%- if prompt_format == 'markdown' -%}
            {{- "## Informations\n\n" -}}
        {%- elif prompt_format == 'html' -%}
            {{- "<informations>\n" -}}
        {%- endif -%}

        {{- "Voici des informations provenant de documents/d'internet. Utilise-les de manière naturelle si elles sont pertinentes." -}}

        {%- for para in paragraphs -%}
            {{- "\n\n" -}}
            {%- if loop.first -%}
                {%- set last_para = {} -%}
            {%- else -%}
                {%- set last_para = paragraphs[loop.index - 2] -%}
            {%- endif -%}

            {% if para['filename'] and para['filename'] != last_para['filename'] -%}
                {{- "- Fichier : " + basename(para['filename']) + "\n" -}}
                {% if 'title' in para %}
                    {{- "- Titre : " + para['title'] + "\n" -}}
                {%- endif -%}
            {% elif para['url'] and para['url'] != last_para['url'] -%}
                {{- "- URL : " + para['url'] + "\n" -}}
                {% if 'title' in para %}
                    {{- "- Titre : " + para['title'] + "\n" -}}
                {%- endif -%}
            {%- endif -%}

            {% if 'page' in para and para['page'] != last_para['page'] -%}
                {{- "- Page #" + para['page']|string + "\n" -}}
            {%- endif -%}

            {% if para['content'] %}
                {% for c in para['content'] %}
                    {% if c['type'] == 'text' %}
                        {{- c['text']|trim -}}
                    {% elif c['type'] == 'image' and image_token %}
                        {{- image_token -}}
                    {% elif c['type'] == 'audio' and audio_token %}
                        {{- audio_token -}}
                    {% elif c['type'] == 'video' and video_token %}
                        {{- video_token -}}
                    {% endif %}
                {% endfor %}
            {%- elif 'type' not in para -%}
                {{- para['text']|trim -}}
            {%- elif para['type'] == 'text' -%}
                {{- para['text'] | trim -}}
            {% elif para['type'] == 'image' and image_token %}
                {{- image_token -}}
            {% elif para['type'] == 'audio' and audio_token %}
                {{- audio_token -}}
            {% elif para['type'] == 'video' and video_token %}
                {{- video_token -}}
            {%- elif para['type'] == 'code' -%}
                {{- "```" + para["language"] + "\n" + para["text"] | trim + "\n```" -}}
            {%- elif para['type'] == 'list' -%}
                {%- for item in para['items'] -%}
                    {{- "\n- " + item|string|trim -}}
                {%- endfor -%}
            {%- elif para['type'] == 'table' -%}
                {%- for item in para['rows'] -%}
                    {{- "\n- " + item|string|trim -}}
                {%- endfor -%}
            {%- elif 'text' in para %}
                {{- para['text']|trim -}}
            {%- endif -%}
        {%- endfor -%}

        {%- if prompt_format == 'html' -%}
            {{- "\n</informations>" -}}
        {%- endif -%}
    """),
    'python_tools_format'   : dedent("""
        {%- if prompt_format == 'markdown' -%}
            {{- "## Environnement Python\n\n" -}}
        {%- elif prompt_format == 'html' -%}
            {{- "<python>\n" -}}
        {%- endif -%}

        {{- "Tu peux exécuter du code Python pour appeler ces fonctions :\n```python\n" + python_signatures + "\n```\n\n" -}}

        {{- "Pour exécuter du code, écris-le dans un bloc :\n```python\n... # ton code\n```\n" -}}
        {{- "Le bloc est exécuté dès qu'il est fermé, et ce qu'il produit t'est donné dans un bloc ```output à la suite ; continue ensuite ta réponse. " -}}
        {{- "Les variables sont conservées d'un bloc à l'autre.\n" -}}
        {{- "L'environnement est restreint : pas d'`import`, ni de définition de fonction ou de classe. Seules ces fonctions et quelques fonctions natives (`len`, `str`, `sorted`, `range`, ...) sont disponibles. " -}}
        {%- if tool_profile == 'control' -%}
            {{- "La valeur de chaque instruction-expression est affichée, comme dans une console, et `print` affiche ses arguments ; `if` et `for` sont autorisés." -}}
        {%- else -%}
            {{- "La valeur de chaque instruction-expression est affichée, comme dans une console." -}}
        {%- endif -%}

        {{- "\n\nSi aucune fonction n'est utile, réponds directement. S'il te manque une information pour appeler une fonction, demande-la à l'utilisateur." -}}

        {%- if prompt_format == 'html' -%}
            {{- "\n</python>" -}}
        {%- endif -%}
    """),
    'instructions_format'   : dedent("""
        {%- if prompt_format == 'markdown' -%}
            {{- "## Instructions\n" -}}
        {%- elif prompt_format == 'html' -%}
            {{- "<instructions>" -}}
        {%- endif -%}

        {% for instruct in instructions %}
            {{- "\n- " + instruct.content|trim -}}
        {% endfor %}

        {%- if prompt_format == 'html' -%}
            {{- "\n</instructions>" -}}
        {%- endif -%}
    """),
    # les fiches épinglées de la mémoire `cards` (`agent`, puis `user`) et l'index des autres fiches : deux
    # sections du prompt système, figées (identiques à l'octet entre deux rafraîchissements)
    'pinned_cards_format'   : dedent("""
        {%- if prompt_format == 'markdown' -%}
            {{- "## Ta mémoire : toi et l'utilisateur\n\n" -}}
        {%- elif prompt_format == 'html' -%}
            {{- "<memoire_permanente>\n" -}}
        {%- endif -%}

        {{- "Ce que tu sais durablement de toi et de l'utilisateur (tes fiches de mémoire permanentes, mises à jour au fil de vos conversations) :\n\n" -}}
        {{- pinned_cards[0]['text']|trim -}}
        {%- if pinned_cards[0]['priority'] -%}
            {{- "\n\nCes fiches sont tenues à jour ; « (avant : …) » y marque un état passé. Si un souvenir les contredit, c'est la fiche qui compte." -}}
        {%- endif -%}

        {%- if prompt_format == 'html' -%}
            {{- "\n</memoire_permanente>" -}}
        {%- endif -%}
    """),
    'memory_index_format'   : dedent("""
        {%- if prompt_format == 'markdown' -%}
            {{- "## Index de ta mémoire\n\n" -}}
        {%- elif prompt_format == 'html' -%}
            {{- "<index_memoire>\n" -}}
        {%- endif -%}

        {{- "Les autres fiches de ta mémoire, tirées de vos conversations passées (une ligne par fiche : son nom — ce qu'elle permet de savoir). " -}}
        {%- if memory_index[0]['compact'] -%}
            {{- "Quand le nom d'une fiche dit déjà son sujet, elle est seulement nommée, à côté d'autres sur la même ligne. " -}}
        {%- endif -%}
        {{- "Sous le nom d'une fiche permanente, ses fiches détaillées." -}}
        {%- if memory_index[0]['read'] -%}
            {{- " Tu ne vois ici que leur description, pas leur contenu : dès que ta réponse dépend d'un détail d'une de ces fiches (un nom, une date, un chiffre, un avis…), appelle d'abord l'outil `read` avec son nom ; si l'information n'y est pas, dis simplement que tu ne sais pas." -}}
        {%- endif -%}
        {{- "\n\n" + memory_index[0]['text']|trim -}}

        {%- if prompt_format == 'html' -%}
            {{- "\n</index_memoire>" -}}
        {%- endif -%}
    """),
    # les résumés de la partie repliée de la session (`SummaryMemory`), précédés de ceux de la fin de
    # la session précédente (`carried`) puis de ceux des autres conversations depuis (`elsewhere`, avec leur
    # `source`) et, dans un fil, de ceux de la conversation d'où il a été ouvert (`parent`), une section du prompt système : horaires absolus uniquement, pour qu'elle reste identique à
    # l'octet entre deux replis
    'summaries_format'  : dedent("""
        {%- set previous  = summaries | selectattr('carried') | list -%}
        {%- set elsewhere = summaries | selectattr('elsewhere') | list -%}
        {%- set parent    = summaries | selectattr('parent') | list -%}
        {%- set current   = summaries | rejectattr('carried') | rejectattr('elsewhere') | rejectattr('parent') | list -%}
        {%- set earlier   = previous or elsewhere or parent -%}
        {%- if prompt_format == 'markdown' -%}
            {{- ("## Plus tôt" if earlier else "## Plus tôt dans cette session") + "\n\n" -}}
        {%- elif prompt_format == 'html' -%}
            {{- ("<plus_tot>" if earlier else "<plus_tot_dans_la_session>") + "\n" -}}
        {%- endif -%}

        {%- if previous -%}
            {{- "Résumé de la fin de votre conversation précédente :" -}}
            {%- for summary in previous -%}
                {{- "\n- [" + timestamp_to_str(summary['t_start']) + " → " + timestamp_to_str(summary['t_end']) + "] " + summary['text']|trim -}}
            {%- endfor -%}
        {%- endif -%}
        {%- if elsewhere -%}
            {{- ("\n\nDepuis, dans d'autres conversations dont les personnes d'ici font aussi partie (la fin de chacune) :" if previous else "Récemment, dans d'autres conversations dont les personnes d'ici font aussi partie (la fin de chacune) :") -}}
            {%- for summary in elsewhere -%}
                {%- set source = summary['source'] -%}
                {{- "\n- [" + timestamp_to_str(summary['t_start']) + " → " + timestamp_to_str(summary['t_end']) + "] " + ("Salon" if source['kind'] == 'group' else "Conversation") -}}
                {%- if source['handle'] -%}
                    {{- " #" + source['handle'] -}}
                {%- endif -%}
                {%- if source['names'] -%}
                    {{- " avec " + source['names'] | join(", ") -}}
                    {%- if source['more'] -%}
                        {{- " et " + source['more'] | string + (" autres" if source['more'] > 1 else " autre") -}}
                    {%- endif -%}
                {%- endif -%}
                {%- if source['description'] -%}
                    {{- " (" + source['description'] | trim + ")" -}}
                {%- endif -%}
                {{- " : " + summary['text']|trim -}}
            {%- endfor -%}
        {%- endif -%}
        {%- if parent -%}
            {{- ("\n\n" if previous or elsewhere else "") + "Avant ce fil, dans la conversation d'où il a été ouvert :" -}}
            {%- for summary in parent -%}
                {{- "\n- [" + timestamp_to_str(summary['t_start']) + " → " + timestamp_to_str(summary['t_end']) + "] " + summary['text']|trim -}}
            {%- endfor -%}
        {%- endif -%}
        {%- if current -%}
            {{- ("\n\n" if earlier else "") + "Résumé des échanges précédents de cette session (les plus récents sont dans l'historique ci-dessous) :" -}}
            {%- for summary in current -%}
                {{- "\n- [" + timestamp_to_str(summary['t_start']) + " → " + timestamp_to_str(summary['t_end']) + "] " + summary['text']|trim -}}
            {%- endfor -%}
        {%- endif -%}

        {%- if prompt_format == 'html' -%}
            {{- "\n" + ("</plus_tot>" if earlier else "</plus_tot_dans_la_session>") -}}
        {%- endif -%}
    """),
    # la date et l'heure du tour (`now`, dans le fuseau de l'agent) : une section opt-in (`current_time` dans
    # `prompt_order` / `last_message_order`), qui change à chaque tour
    'current_time_format'   : dedent("""
        {%- if prompt_format == 'markdown' -%}
            {{- "## Date et heure\n\n" -}}
        {%- elif prompt_format == 'html' -%}
            {{- "<date_heure>\n" -}}
        {%- endif -%}

        {{- "Date et heure actuelles : " + format_datetime(current_time, 'fr') + "." -}}

        {%- if prompt_format == 'html' -%}
            {{- "\n</date_heure>" -}}
        {%- endif -%}
    """),
    'history_prefix' : dedent("""
        {%- if prompt_format == 'markdown' -%}
            {{- "## Historique de conversation\n\n" -}}
        {%- elif prompt_format == 'html' -%}
            {{- "<conversation>\n" -}}
        {%- endif -%}
        {{- "Voici les derniers messages de la conversation. Utilise-les pour contextualiser ta réponse et tes raisonnements.\n" -}}
    """),
    # un message d'utilisateur d'un salon (`is_group`) commence par le nom de son auteur
    'message_format'    : dedent("""
        {%- if is_group and message['role'] == 'user' and message.get('user') -%}
            {{- message.get('user') + " : " -}}
        {%- endif -%}

        {%- if message['attachments'] -%}
            {{- "Attachments:" -}}
            {%- if message['attachments']|length == 1 -%}
                {{- " " + message['attachments'][0] + "\n\n" -}}
            {%- else -%}
                {%- for file in message['attachments'] -%}
                    {{- "\n- " + file -}}
                {%- endfor -%}
                {{- "\n\n" -}}
            {%- endif -%}
        {%- endif -%}

        {%- if text is string -%}
            {{- text -}}
        {%- endif -%}
    """),
    # les blocs de chaque tour (working memory, agenda, extraits de fiches, souvenirs) : rendus au début du dernier
    # message (`last_message_order`, le défaut) ou en sections du prompt système (`prompt_order`) — `in_last_message`
    # dit où (le message qu'ils concernent : « ce message » / « le dernier message de l'utilisateur »)
    # et `before_message` marque le dernier bloc du dernier message, juste avant son texte
    'working_memory_format'   : dedent("""
        {%- if working_memory -%}
            {%- if prompt_format == 'markdown' -%}
                {{- "## À retenir (cette session)\n\n" -}}
            {%- elif prompt_format == 'html' -%}
                {{- "<a_retenir>\n" -}}
            {%- else -%}
                {{- "À retenir (cette session) :\n" -}}
            {%- endif -%}
            {{- "Des messages précédents de cette session, que l'utilisateur t'a demandé de garder en tête. Tu y as déjà répondu : n'y réponds pas de nouveau. Sers-t'en seulement si son " + ("nouveau" if in_last_message else "dernier") + " message s'y rapporte." -}}
            {%- for item in working_memory -%}
                {%- if item.role == 'assistant' -%}
                    {{- "\n  (ta réponse : " + item.text|trim|replace("\n", "\n  ") + ")" -}}
                {%- else -%}
                    {{- "\n- " + (item.user + " : " if is_group and item.user else "") + "« " + item.text|trim|replace("\n", "\n  ") + " »" -}}
                {%- endif -%}
            {%- endfor -%}
            {%- if prompt_format == 'html' -%}
                {{- "\n</a_retenir>" -}}
            {%- endif -%}
            {%- if before_message -%}
                {{- "\n\nSon nouveau message :" -}}
            {%- endif -%}
        {%- endif -%}
    """),
    # l'état courant de la conversation (`StateMemory`) : une ligne par case, avec son ancienneté, déjà rendue
    'state_format'   : dedent("""
        {%- if state -%}
            {%- if prompt_format == 'markdown' -%}
                {{- "## Situation actuelle\n\n" -}}
            {%- elif prompt_format == 'html' -%}
                {{- "<situation>\n" -}}
            {%- else -%}
                {{- "Situation actuelle :\n" -}}
            {%- endif -%}
            {{- "Où vous en êtes en ce moment, d'après vos derniers échanges, avec l'ancienneté de chaque information. C'est l'arrière-plan de la conversation : tiens-en compte sans le rappeler à chaque message. Une information ancienne peut ne plus être vraie. Si la conversation récente la contredit, c'est la conversation qui a raison.\n" -}}
            {{- state[0]['text']|trim -}}
            {%- if prompt_format == 'html' -%}
                {{- "\n</situation>" -}}
            {%- endif -%}
        {%- endif -%}
    """),
    # ce que l'outil d'un fil en montre maintenant (`InnerTool.agent_view`, ex. un plateau) : déjà rendu
    'agent_view_format'      : dedent("""
        {%- if agent_view -%}
            {%- if prompt_format == 'markdown' -%}
                {{- "## Le fil en ce moment\n\n" -}}
            {%- elif prompt_format == 'html' -%}
                {{- "<fil>\n" -}}
            {%- else -%}
                {{- "Le fil en ce moment :\n" -}}
            {%- endif -%}
            {{- "Ce que montre le fil où tu es, à jour à ce message. Il change au fil de vos échanges et de tes appels.\n" -}}
            {{- agent_view|trim -}}
            {%- if prompt_format == 'html' -%}
                {{- "\n</fil>" -}}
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
                {{- "Agenda :\n" -}}
            {%- endif -%}
            {{- "Aujourd'hui : " + agenda[0]['today'] + ". Les événements prévus de ton agenda autour d'aujourd'hui (rappelle-les si c'est utile, sans les réciter) :\n" -}}
            {{- agenda[0]['text']|trim -}}
            {%- if prompt_format == 'html' -%}
                {{- "\n</agenda>" -}}
            {%- endif -%}
        {%- endif -%}
    """),
    'cards_format'   : dedent("""
        {%- if cards -%}
            {%- if prompt_format == 'markdown' -%}
                {{- "## Fiches de ta mémoire\n\n" -}}
            {%- elif prompt_format == 'html' -%}
                {{- "<fiches>\n" -}}
            {%- else -%}
                {{- "Fiches de ta mémoire :\n" -}}
            {%- endif -%}
            {{- "Des extraits des fiches de ta mémoire qui semblent concerner " + ("ce message" if in_last_message else "le dernier message de l'utilisateur") + " (déjà lus pour toi). Appuie-toi dessus s'ils sont pertinents, ignore-les sinon." -}}
            {%- for item in cards -%}
                {{- "\n\n" + item['text']|trim -}}
            {%- endfor -%}
            {%- if prompt_format == 'html' -%}
                {{- "\n</fiches>" -}}
            {%- endif -%}
        {%- endif -%}
    """),
    'episodic_format'   : dedent("""
        {%- if episodic -%}
            {%- if prompt_format == 'markdown' -%}
                {{- "## Souvenirs\n\n" -}}
            {%- elif prompt_format == 'html' -%}
                {{- "<souvenirs>\n" -}}
            {%- else -%}
                {{- "Souvenirs :\n" -}}
            {%- endif -%}
            {{- "Des extraits de vos échanges passés qui pourraient concerner " + ("ce message" if in_last_message else "le dernier message de l'utilisateur") + ". Appuie-toi dessus s'ils sont pertinents, ignore-les sinon." -}}
            {%- for item in episodic -%}
                {{- "\n- [" + timestamp_to_str(item['t_start']) + ", " + relative_time(item['t_start'], now, 'fr') + "] " -}}
                {%- if item['kind'] == 'summary' -%}
                    {{- item['text']|trim -}}
                {%- else -%}
                    {{- (item['user'] or 'Utilisateur') + " : " + item['user_text']|trim -}}
                    {%- if item['answer_text'] -%}
                        {{- "\n  (ta réponse : " + item['answer_text']|trim + ")" -}}
                    {%- endif -%}
                {%- endif -%}
            {%- endfor -%}
            {%- if prompt_format == 'html' -%}
                {{- "\n</souvenirs>" -}}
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
        "Tu es un assistant IA. Tu dois répondre du mieux possible aux demandes de l'utilisateur en utilisant les informations fournies."
    )
}

prompts_expert   = {
    'personnality' : (
        "Tu es un expert en {domain} avec le background suivant : {background}\n\n",
        "Réponds du mieux possible aux questions qui te sont posées."
    )
}

prompts_rag    = {
    'prefix'    : dedent("""
        {{- "\n\nRéponds UNIQUEMENT sur base des informations fournies !\n" -}}

        {% if add_source %}
            {{- "La réponse doit explicitement mentionner les sources, par exemple en commençant par `comme mentionné dans ...`, ou `Selon ...`." -}}
        {% endif %}

        {{- "Si aucune information n'est pertinente, demande plus de précisions à l'utilisateur,\nSi la question n'a pas de rapport avec les informations, ne réponds pas.\n" -}}
    """)
}


prompts_translate    = {
    'prefix'    : dedent("""
        {%- if not target_lang -%}
            {% set target_lang = 'anglais' %}
        {%- endif -%}

        {{- "Traduis ce texte en " + target_lang + ":\n\n" -}}
    """),
    'answer_start'  : 'La traduction est :\n\n',
}

prompts_reformulate  = {
    'prefix'    : 'Réécris ce texte **sans expliquer les changements** en améliorant le style, la grammaire et la fluidité :\n\n'
}

prompts_describe  = {
    'prefix'    : 'Décris de manière générale le contenu de ce texte :\n\n'
}

prompts_summarize  = {
    'prefix'    : 'Ecris un résumé de ce texte en gardant les informations importantes :\n\n'
}

prompts_extract_entities  = {
    'suffix'    : dedent("""
        {{- "Retrouve les informations demandées et fais-en un résumé clair et concis au format JSON. Si une information est manquante, mets `null`.\n\n" }}

        {{- "Voici les informations à extraire :\n```json\n{\n" }}
        {%- for key, value in entities.items() %}
            {{- "    '" + key + "': # " + value + "\n" }}
        {%- endfor %}
        {{- "}\n```\n" -}}
    """),
    'answer_start'  : "Voici les informations demandées :\n\n```json\n",
    'stop_condition'    : lambda text: text.rstrip().endswith('```')
}
