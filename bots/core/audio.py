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

"""
    The conversions between the raw PCM of the platforms and the `float32` signals of the models (in [-1, 1]).
"""

import logging
import numpy as np

logger = logging.getLogger(__name__)

PCM_DTYPE   = 'int16'

def to_float(audio):
    """ An integer signal (e.g. `int16` PCM samples) as a `float32` signal in [-1, 1] """
    audio = np.asarray(audio)
    if not np.issubdtype(audio.dtype, np.integer): return audio.astype('float32')
    return (audio / np.iinfo(audio.dtype).max).astype('float32')

def to_integer(audio, dtype = PCM_DTYPE):
    """ A `float32` signal in [-1, 1] as integer samples of `dtype` (left as is when already of `dtype`) """
    audio = np.asarray(audio)
    if audio.dtype == np.dtype(dtype): return audio
    return (audio.astype('float32') * np.iinfo(dtype).max).astype(dtype)

def pcm_to_array(data, dtype = PCM_DTYPE):
    """ Raw little-endian PCM bytes as a `float32` signal (a trailing incomplete sample is dropped) """
    itemsize = np.dtype(dtype).itemsize
    if len(data) % itemsize:
        logger.warning('Truncating a PCM payload of {} bytes (not a multiple of {})'.format(len(data), itemsize))
        data = data[: len(data) - (len(data) % itemsize)]
    return to_float(np.frombuffer(data, dtype = dtype))

def array_to_pcm(audio, dtype = PCM_DTYPE):
    """ A `float32` signal (its first channel) as raw little-endian PCM bytes """
    audio = np.asarray(audio)
    if audio.ndim > 1: audio = audio[0]
    return to_integer(audio, dtype).tobytes()
