from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from faster_whisper.transcribe import Word

TECHNICAL_PHRASES = (
    "mixture of experts", "layer normalization", "batch normalization", "flow matching",
    "cross attention", "self attention", "gradient descent", "KV cache",
    "classifier-free guidance", "diffusion transformer", "retrieval augmented generation",
)
HOTWORDS = ", ".join((*TECHNICAL_PHRASES, "MoE", "Top-k", "softmax", "backpropagation", "PyTorch",
                      "Qwen", "LoRA", "DDPM", "DDIM", "U-Net", "CLIP"))
PHRASE_KEYS = {tuple(re.findall(r"[a-z]+", phrase.lower())): phrase for phrase in TECHNICAL_PHRASES}
CYRILLIC = re.compile(r"[а-яё]", re.IGNORECASE)


def has_uncertain_russian_words(words: Sequence[Word]) -> bool:
    return any(
        word.probability < .72 and word.end - word.start >= .16 and CYRILLIC.search(word.word)
        for word in words
    )


def restore_english_terms(primary: Sequence[Word], alternative: Sequence[Word]) -> str:
    """Use recognized English phrases only over a matching, uncertain audio interval."""
    keys = [tuple(re.findall(r"[a-z]+", word.word.lower())) for word in alternative]
    replacements = {}
    next_primary = 0
    for start in range(len(keys)):
        for end in range(start + 1, min(start + 4, len(keys)) + 1):
            phrase = PHRASE_KEYS.get(sum(keys[start:end], ()))
            if not phrase:
                continue
            spoken = alternative[start:end]
            left, right = spoken[0].start, spoken[-1].end
            if right - left < .35 or sum(word.probability for word in spoken) / len(spoken) < .72:
                continue
            matched = [
                i for i in range(next_primary, len(primary))
                if min(primary[i].end, right) - max(primary[i].start, left)
                > .55 * (primary[i].end - primary[i].start)
            ]
            if not matched:
                continue
            first, last = matched[0], matched[-1]
            original = primary[first:last + 1]
            overlap = min(right, original[-1].end) - max(left, original[0].start)
            if overlap < .72 * (right - left) or not has_uncertain_russian_words(original):
                continue
            if sum(word.probability for word in original) / len(original) >= .78:
                continue
            prefix = re.match(r"^\W*", original[0].word)[0]
            suffix = re.search(r"\W*$", original[-1].word)[0]
            replacements[first] = (last, prefix + phrase + suffix)
            next_primary = last + 1
            break

    text = []
    index = 0
    while index < len(primary):
        end, value = replacements.get(index, (index, primary[index].word))
        text.append(value)
        index = end + 1
    return "".join(text).strip()
