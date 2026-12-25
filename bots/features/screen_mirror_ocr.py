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

import os
import time
import logging
import requests

from .feature import Feature
from .tts_feature import TTSFeature
from utils import Process, run_in_thread
from ..core import PersistentState, Translation, command

logger = logging.getLogger(__name__)

RUN_IN_BACKGROUND   = True
# the address of the screen mirror until the command `set_ip` sets one
SCREEN_MIRROR_URL   = os.environ.get('SCREEN_MIRROR_URL')

_replacements = {
    'i' : '!', 'l' : '!', 'a' : 'a', 'à' : 'à', 'y' : 'y', 'garcon' : 'garçon', 'ca' : 'ça', '2' : '?', '7' : '?', "I'" : "l'", '/' : '!'
}
_replacements.update({
    l : _replacements.get(l, '') for l in 'abcdefghijklmnopqrstuvwxyz'
})


# NB : la lecture audio est bloquante par défaut (`play_audio(blocking = True)`), ce qui
# fournit la contre-pression voulue sur la queue TTS — pas besoin de le configurer ici
TTS_CONFIG = {
    'play'  : 2,

    'replacements'  : _replacements,
    'max_repetition'    : 3,
    'pattern_format'    : r"\b({})\b(?!')",
        
    'embeddings'    : 0
}

OCR_CONFIG  = {
    'model'     : 'crnn_latin_attn_5',
    'detector'  : 'east',
    'log_level' : 'time',
    'gpu_memory'    : 4096,
    
    # stream config
    'fps'   : 3,
    'show'  : False,
    'max_time'  : 60 * 30,  # 30 minutes
    'buffer_size'   : 1,
    'wait_factor'   : 1. / 30.,
    # save config
    'save'  : True,
    'display'   : False,
    'save_stream'   : True,
    'save_frames'   : True,
    'save_transformed'  : False,
    'save_in_parallel'  : True,
    # generation config
    'text_threshold'    : -0.15,

    # combinaison lignes/paragraphes (cf `utils/image/bounding_box/combination.py`) :
    # - `y_norm` : normalisation du critère "même ligne" ('mean' tolère une boîte de hauteur
    #   gonflée dans la paire ; 'max' = ancien comportement strict)
    # - `line_gap_factor` : agressivité du rattachement des continuations de ligne aux
    #   paragraphes (écart max = facteur × hauteur ; 0/None désactive la passe)
    'y_norm'    : 'mean',
    'line_gap_factor'   : 2.0,
    # - `sanitize_lines` : reconstruit les lignes de chaque paragraphe depuis les boxes de
    #   mots (clustering des centres-y) et garantit des bandes-y disjointes entre lignes
    #   (anti-mélange de lignes dans les crops CRNN) ; `line_split_factor` = écart de
    #   centres (× hauteur médiane) séparant deux lignes
    'sanitize_lines'    : False,
    'line_split_factor' : 0.6,

    # de-duplication : `True` = pipeline `RegionTracker` (mémoire spatiale position→texte,
    # cf `models/ocr/region_tracker.py`), `False` = pipeline legacy (RepetitionFilter + IoA
    # + emitted_texts). `tracker_config` permet d'overrider les hyperparamètres du tracker
    # (n_stable, max_missing, stability_threshold, geometry_threshold, erosion,
    # text_dist_threshold, ...)
    'track_regions' : True,
    'tracker_config'    : {},


    'use_xla'   : False,
    'num_beams' : 10,
    'length_power'  : 0.2,
    'attn_mask_offset'  : 16,
    'attn_mask_win_len' : 32,
    'detector_kwargs'   : {'use_xla' : True}
}

IP_UPDATED_MESSAGE   = Translation(
    en  = 'IP has been updated successfully :',
    fr  = "L'IP a bien été mise à jour !"
)

class ScreenMirrorOCR(Feature):
    """
        Read aloud the text of a mirrored screen : an OCR process reads the stream of the screen mirror (its address
        kept in `{directory}/state.json`, set by the command `set_ip`, `SCREEN_MIRROR_URL` by default) and speaks the new texts through its TTS. In the
        background, a cycle waits for the mirror, then runs the OCR until the stream stops ; the TTS stays loaded from
        one cycle to the next, stopped when the mirror is unreachable

        Arguments :
            - tts   : the `TTSFeature` speaking the texts (its `model` given)
    """
    def __init__(self, tts):
        super().__init__()
        self.tts    = tts
        self.state  = None
        self._process_ocr   = None

    def set_bot(self, bot):
        super().set_bot(bot)
        self.tts.set_bot(bot)

        os.makedirs(self.directory, exist_ok = True)
        self.state  = PersistentState(
            os.path.join(self.directory, 'state.json'), ip = SCREEN_MIRROR_URL
        )
        if not self.state['ip']:
            logger.warning('No screen mirror address : set `SCREEN_MIRROR_URL` or use the command `set_ip`')

        if RUN_IN_BACKGROUND: self.background_ocr()
        
        return self

    @property
    def directory(self):
        return os.path.join(self.bot.directory, 'screen_mirror') if self.bot else ''
    
    @property
    def directory_ocr(self):
        return os.path.join(self.directory, 'ocr')
    
    @property
    def directory_tts(self):
        return os.path.join(self.directory, 'tts')

    def _wait_server(self, n_trials = -1, wait_time = 5):
        logger.info('Start waiting for screen streaming server...')
        if n_trials <= 0: n_trials = 1000000

        for i in range(n_trials):
            try:
                requests.get(self.state['ip'], timeout = wait_time)
                return True
            except requests.RequestException as e:
                # serveur injoignable = coupé volontairement (une relance auto aurait
                # répondu) : le TTS est stoppé pour libérer le GPU en attendant
                self.stop_tts()
                logger.debug('Trial #{} failed, waiting for {} sec...'.format(i, wait_time))
                time.sleep(wait_time)

        return False

    def start(self):
        if self._process_ocr is None:
            from models.ocr import stream
            
            tts_config = {** TTS_CONFIG, 'directory' : self.directory_tts}

            # `start` keeps the running process : the TTS survives the cycles of the OCR (stopped by `stop_tts` only)
            self.tts.start(** tts_config)
            # a round-trip that starts the loading, without waiting for it
            self.tts.is_running()
            
            ocr_config = {** OCR_CONFIG, 'directory' : self.directory_ocr, 'stream' : self.state['ip']}
            self._process_ocr = Process(
                stream, name = 'ocr', callbacks = self.tts, ** ocr_config
            ).start()
        
        return self

    def stop_ocr(self):
        if self._process_ocr is not None:
            self._process_ocr.stop()
            self._process_ocr   = None

    def stop_tts(self):
        self.tts.stop()

    def stop(self):
        self.stop_ocr()
        self.stop_tts()

    def join(self):
        if self._process_ocr is not None: self._process_ocr.join()

    @run_in_thread(daemon = True)
    def background_ocr(self):
        while True:
            if not self._wait_server(n_trials = -1): continue
            logger.info('Connection established ! Starting OCR...')
            try:
                self.start().join()
            except Exception:
                logger.exception('OCR cycle failed !')
                time.sleep(5)   # évite un crash-loop serré si l'erreur est immédiate
            finally:
                # ne stoppe que l'OCR : le TTS reste chargé pour le cycle suivant
                self.stop_ocr()

    @command(description = Translation(en = 'Set stream IP', fr = "Met à jour l'IP"))
    def set_ip(self, message, ip):
        if isinstance(ip, int): ip = '192.168.1.{}'.format(ip)
        self.state['ip'] = 'http://{}:8989'.format(ip)
        
        return IP_UPDATED_MESSAGE