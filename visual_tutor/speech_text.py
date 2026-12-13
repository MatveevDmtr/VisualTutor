"""Convert tutor prose and common mathematical notation into speakable text."""

import re
from collections import deque
from collections.abc import Callable

MATH_SPAN = re.compile(r"\\\((.*?)\\\)|\\\[(.*?)\\\]|(?<!\\)\$\$(.*?)\$\$|(?<!\\)\$([^$\n]+)\$", re.DOTALL)
MATH_TOKEN = re.compile(r"\\[A-Za-z]+|\d+(?:\.\d+)?|[A-Z](?![a-z])|[A-Za-z]+|[А-Яа-яЁё]+|\S")
RAW_ARGUMENT = r"\{(?:[^{}]|\{[^{}]*\})*\}"
BARE_INDEX = re.compile(
    rf"(?<![\w\\])(?:[A-Z]{{1,4}}|[a-z])(?:[_^](?:{RAW_ARGUMENT}|\\[A-Za-z]+|[A-Za-z0-9]+))+(?!\w)"
)
SUBSCRIPTS = "₀₁₂₃₄₅₆₇₈₉ₐₑᵢⱼₖₘₙₒₚᵣₛₜᵤᵥₓ₊₋"
SUBSCRIPT_TABLE = str.maketrans(SUBSCRIPTS, "0123456789aeijkmnoprstuvx+-")
UNICODE_INDEX = re.compile(rf"(?<!\w)([A-Za-z])([{SUBSCRIPTS}]+)(?!\w)")
LATIN_TOKEN = r"[A-Za-z][A-Za-z0-9]*(?:[-.'’][A-Za-z0-9]+)*"
LATIN_WORD = re.compile(rf"(?<![A-Za-z0-9]){LATIN_TOKEN}")
NUMBER = re.compile(r"\b(\d+)[.,](\d+)\b")
INTEGER = re.compile(r"(?<!\w)([-−]?)([0-9]+)(?!\w)")
TOKEN_INFLECTION = re.compile(r"\bтокен(?:ами|ах|ам|ов|ом|а|у|е|ы)?\b", re.IGNORECASE)
INITIALISM = re.compile(r"\b([A-Z]{2,})(?:[-‑–]?(\d+))?\b")
STANDALONE_LETTER = re.compile(r"(?<![\w'’])[A-Z](?!\w|['’][A-Za-z])")
MATH_ENVIRONMENT = re.compile(
    r"\\(?:begin|end)\s*\{(?:align(?:ed|at)?|gather(?:ed)?|split|equation|"
    r"multline|(?:[pbBvV]?matrix)|cases)\*?\}"
)

SYMBOLS = {
    "π": ("пи", "pi"),
    "α": ("альфа", "alpha"),
    "β": ("бета", "beta"),
    "θ": ("тета", "theta"),
    "Σ": ("сумма", "sum"),
    "σ": ("сигма", "sigma"),
    "Δ": ("дельта", "delta"),
    "²": ("в квадрате", "squared"),
    "³": ("в кубе", "cubed"),
    "+": ("плюс", "plus"),
    "-": ("минус", "minus"),
    "−": ("минус", "minus"),
    "×": ("умножить на", "times"),
    "·": ("умножить на", "times"),
    "*": ("умножить на", "times"),
    "/": ("делённое на", "divided by"),
    "=": ("равно", "equals"),
    "≈": ("примерно равно", "is approximately"),
    "<": ("меньше", "less than"),
    ">": ("больше", "greater than"),
    "≤": ("меньше или равно", "less than or equal to"),
    "≥": ("больше или равно", "greater than or equal to"),
    "→": ("переходим к", "leads to"),
    "∞": ("бесконечность", "infinity"),
    "±": ("плюс-минус", "plus or minus"),
    "≠": ("не равно", "does not equal"),
    "∈": ("принадлежит", "belongs to"),
    "∉": ("не принадлежит", "does not belong to"),
    "∫": ("интеграл", "integral"),
    "∂": ("частная производная", "partial derivative"),
    "∇": ("градиент", "gradient"),
    "γ": ("гамма", "gamma"),
    "δ": ("дельта", "delta"),
    "ε": ("эпсилон", "epsilon"),
    "η": ("эта", "eta"),
    "λ": ("лямбда", "lambda"),
    "μ": ("мю", "mu"),
    "ρ": ("ро", "rho"),
    "τ": ("тау", "tau"),
    "φ": ("фи", "phi"),
    "ψ": ("пси", "psi"),
    "ω": ("омега", "omega"),
    "∏": ("произведение", "product"),
    "⇒": ("следовательно", "implies"),
    "⊙": ("поэлементно умножить на", "element-wise times"),
}
COMMANDS = {
    r"\pi": "π",
    r"\alpha": "α",
    r"\beta": "β",
    r"\theta": "θ",
    r"\sum": "Σ",
    r"\sigma": "σ",
    r"\Delta": "Δ",
    r"\cdot": "·",
    r"\times": "×",
    r"\div": "/",
    r"\leq": "≤",
    r"\le": "≤",
    r"\geq": "≥",
    r"\ge": "≥",
    r"\approx": "≈",
    r"\to": "→",
    r"\infty": "∞",
    r"\pm": "±",
    r"\neq": "≠",
    r"\ne": "≠",
    r"\in": "∈",
    r"\notin": "∉",
    r"\int": "∫",
    r"\partial": "∂",
    r"\nabla": "∇",
    r"\cos": "cosine",
    r"\sin": "sine",
    r"\tan": "tangent",
    r"\log": "logarithm",
    r"\ln": "natural logarithm",
    r"\exp": "exponential",
    r"\sinh": "hyperbolic sine",
    r"\cosh": "hyperbolic cosine",
    r"\tanh": "hyperbolic tangent",
    r"\max": "maximum",
    r"\min": "minimum",
    r"\argmax": "index of the maximum",
    r"\argmin": "index of the minimum",
    r"\gamma": "γ",
    r"\delta": "δ",
    r"\epsilon": "ε",
    r"\varepsilon": "ε",
    r"\eta": "η",
    r"\lambda": "λ",
    r"\mu": "μ",
    r"\rho": "ρ",
    r"\tau": "τ",
    r"\phi": "φ",
    r"\varphi": "φ",
    r"\psi": "ψ",
    r"\omega": "ω",
    r"\prod": "∏",
    r"\rightarrow": "→",
    r"\Rightarrow": "⇒",
    r"\implies": "⇒",
    r"\odot": "⊙",
}
FUNCTIONS = {
    "cosine": "косинус",
    "sine": "синус",
    "tangent": "тангенс",
    "logarithm": "логарифм",
    "natural logarithm": "натуральный логарифм",
    "exponential": "экспонента",
    "hyperbolic sine": "гиперболический синус",
    "hyperbolic cosine": "гиперболический косинус",
    "hyperbolic tangent": "гиперболический тангенс",
    "maximum": "максимум",
    "minimum": "минимум",
    "index of the maximum": "индекс максимума",
    "index of the minimum": "индекс минимума",
}
ACCENTS = {
    r"\hat": ("с крышкой", "hat"),
    r"\widehat": ("с крышкой", "hat"),
    r"\bar": ("с чертой", "bar"),
    r"\overline": ("с чертой", "bar"),
    r"\vec": ("со стрелкой", "vector"),
    r"\dot": ("с точкой", "dot"),
    r"\ddot": ("с двумя точками", "double dot"),
    r"\tilde": ("с тильдой", "tilde"),
}
MATH_COMMAND = re.compile(
    r"(?:" + "|".join(map(re.escape, (*COMMANDS, *ACCENTS, r"\frac", r"\dfrac", r"\tfrac", r"\sqrt", r"\lim"))) + r")\b"
)
WRAPPERS = {r"\mathrm", r"\mathsf", r"\mathbf", r"\mathbb", r"\mathcal", r"\operatorname", r"\text", r"\mbox"}
RAW_FORMULA = re.compile(rf"\\[A-Za-z]+(?:\s*{RAW_ARGUMENT}){{1,2}}|\\[A-Za-z]+(?:\s+[A-Za-z0-9]\b)?")
INLINE_MATH = re.compile(rf"{BARE_INDEX.pattern}|{RAW_FORMULA.pattern}")
RUSSIAN_LETTERS = dict(
    zip(
        "abcdefghijklmnopqrstuvwxyz",
        [
            "а",
            "бэ",
            "цэ",
            "дэ",
            "е",
            "эф",
            "гэ",
            "аш",
            "и",
            "джей",
            "ка",
            "эль",
            "эм",
            "эн",
            "о",
            "пэ",
            "кью",
            "эр",
            "эс",
            "тэ",
            "у",
            "ви",
            "дубль-вэ",
            "икс",
            "игрек",
            "зэт",
        ],
        strict=True,
    )
)
MATH_LETTERS = RUSSIAN_LETTERS | {"g": "джи", "i": "ай", "A": "эй", "K": "кэй", "O": "оу"}
GLOSSARY = {
    "self-attention": "сэлф-атте́ншн",
    "cross-attention": "кросс-атте́ншн",
    "attention": "атте́ншн",
    "layer normalization": "лэйер нормализе́йшн",
    "gradient descent": "грэ́йдиент дисэ́нт",
    "key-value cache": "ки вэ́лью кэш",
    "dropout": "дро́паут",
    "softmax": "софтма́кс",
    "embedding": "эмбе́ддинг",
    "embeddings": "эмбе́ддинги",
    "transformer": "трансфо́рмер",
    "backpropagation": "бэкпропаге́йшн",
    "PyTorch": "Пайто́рч",
    "Qwen": "Квэ́н",
    "LoRA": "Ло́ра",
    "ReLU": "рэлу́",
    "GELU": "джэлу́",
}
ACRONYMS = {
    "LLM": "эль эль э́м", "VLM": "ви эль э́м", "MoE": "мо́ е", "GPT": "джи пи ти́", "RAG": "ра́г",
}
INITIALISM_LETTERS = RUSSIAN_LETTERS | {
    "c": "си", "g": "джи", "h": "эйч", "p": "пи", "t": "ти", "w": "дабл-ю", "y": "уай",
}
WORDS = re.compile(r"\b(?:" + "|".join(map(re.escape, GLOSSARY)) + r")\b", re.IGNORECASE)
TERM_PRONUNCIATION = {term.casefold(): value for term, value in GLOSSARY.items()}
FORMULA_IN_TEXT = ("формула приведена на доске", "formula shown on the board")
IPA_TO_CYRILLIC = {
    "aɪ": "ай", "eɪ": "эй", "oʊ": "оу", "aʊ": "ау", "ɔɪ": "ой", "tʃ": "ч", "dʒ": "дж",
    "i": "и", "ɪ": "и", "e": "э", "ɛ": "э", "æ": "э", "ɑ": "а", "ɒ": "о",
    "ʌ": "а", "ə": "э", "ɚ": "эр", "ɝ": "ёр", "ɔ": "о", "o": "о", "ʊ": "у", "u": "у",
    "p": "п", "b": "б", "t": "т", "d": "д", "k": "к", "g": "г", "ɡ": "г",
    "f": "ф", "v": "в", "θ": "с", "ð": "з", "s": "с", "z": "з", "ʃ": "ш", "ʒ": "ж",
    "h": "х", "m": "м", "n": "н", "ŋ": "нг", "l": "л", "ɹ": "р", "r": "р", "w": "у", "j": "й",
    "ɾ": "т", " ": " ",
}
IPA_SOUND = re.compile("|".join(IPA_TO_CYRILLIC))
ACRONYM = re.compile(
    r"(?<!\w)(" + "|".join(ACRONYMS) + r")(?:[-‑–]?(\d+))?(?!\w)",
    re.IGNORECASE,
)
ACRONYM_PRONUNCIATION = {term.casefold(): value for term, value in ACRONYMS.items()}
UNITS = (
    "ноль", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять",
    "десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать", "пятнадцать",
    "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать",
)
TENS = ("", "десять", "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят",
        "семьдесят", "восемьдесят", "девяносто")
HUNDREDS = ("", "сто", "двести", "триста", "четыреста", "пятьсот",
            "шестьсот", "семьсот", "восемьсот", "девятьсот")
SCALES = (
    ("миллиард", "миллиарда", "миллиардов"),
    ("миллион", "миллиона", "миллионов"),
    ("тысяча", "тысячи", "тысяч"),
)


def _russian_integer(digits: str) -> str:
    if len(digits) > 12 or (len(digits) > 1 and digits.startswith("0")):
        return " ".join(UNITS[int(digit)] for digit in digits)
    number = int(digits)
    parts = []
    for power, names in zip((9, 6, 3), SCALES, strict=True):
        group, number = divmod(number, 10**power)
        if group:
            ending = group % 10
            form = 2 if 11 <= group % 100 <= 14 else (0 if ending == 1 else 1 if 2 <= ending <= 4 else 2)
            group_words = _russian_hundreds(group, feminine=power == 3)
            parts.extend((group_words, names[form]))
    if number or not parts:
        parts.append(_russian_hundreds(number) if number else UNITS[0])
    return " ".join(parts)


def _russian_hundreds(value: int, *, feminine: bool = False) -> str:
    hundreds, value = divmod(value, 100)
    tens, units = divmod(value, 10) if value >= 20 else (0, value)
    word = {1: "одна", 2: "две"}.get(units, UNITS[units]) if feminine else UNITS[units]
    return " ".join(filter(None, (HUNDREDS[hundreds], TENS[tens], word if units else "")))


def _decimal(match: re.Match, english: bool) -> str:
    if not english:
        fraction = " ".join(UNITS[int(digit)] for digit in match[2])
        return f"{_russian_integer(match[1])} запятая {fraction}"
    fraction = " ".join(match[2]) if match[2].startswith("0") else match[2]
    return f"{match[1]} point {fraction}"


def _acronym(match: re.Match, english: bool) -> str:
    name = match[1]
    if english:
        words = "rag" if name.casefold() == "rag" else " ".join(name.upper())
    else:
        words = ACRONYM_PRONUNCIATION[name.casefold()]
    return f"{words} {match[2]}" if match[2] else words


def _spell_initialism(match: re.Match, english: bool) -> str:
    letters = match[1] if english else [INITIALISM_LETTERS[letter.lower()] for letter in match[1]]
    return " ".join([*letters, match[2]] if match[2] else letters)


class _Math:
    def __init__(self, text: str, english: bool):
        text = MATH_ENVIRONMENT.sub(" ", text).replace(r"\\", " ; ")
        text = re.sub(r"\\[,;:! ]", " ", text)
        text = re.sub(r"(?<=[QKV])(?=[QKV])", " × ", text)
        if not english and NUMBER.fullmatch(text.strip()):
            text = NUMBER.sub(lambda match: _decimal(match, english), text)
        self.tokens = deque(MATH_TOKEN.findall(text))
        self.english = english
        self.unsupported = False

    def compound(self, value: str) -> bool:
        return any(f" {SYMBOLS[symbol][self.english]} " in value for symbol in ("+", "-", "/", "×"))

    def grouped(self, value: str) -> str:
        if not self.compound(value):
            return value
        return (
            f"open parenthesis {value} close parenthesis"
            if self.english
            else f"открываем скобку, {value}, закрываем скобку"
        )

    def read(self, until: str = "", depth: int = 0) -> str:
        parts = []
        while self.tokens:
            if self.tokens[0] == until:
                self.tokens.popleft()
                break
            parts.append(self.atom(depth))
        return " ".join(filter(None, parts))

    def atom(self, depth: int) -> str:
        if not self.tokens:
            return ""
        token = self.tokens.popleft()
        if depth >= 20:
            return ""
        if token == "{":
            return self.read("}", depth + 1)
        if token in WRAPPERS:
            value = self.atom(depth + 1)
            if token == r"\operatorname" and rf"\{value}" in COMMANDS:
                function = COMMANDS[rf"\{value}"]
                return function if self.english else FUNCTIONS.get(function, value)
            return value
        if token in ACCENTS:
            return f"{self.atom(depth + 1)} {ACCENTS[token][self.english]}"
        if token == "|":
            if "|" not in self.tokens:
                self.unsupported = True
                return ""
            value = self.read("|", depth + 1)
            return ("absolute value of " if self.english else "модуль ") + value
        if token in (r"\frac", r"\dfrac", r"\tfrac"):
            numerator, denominator = self.atom(depth + 1), self.atom(depth + 1)
            middle = "divided by" if self.english else "делённое на"
            return f"{self.grouped(numerator)} {middle} {self.grouped(denominator)}"
        if token == r"\sqrt":
            root = "square root of" if self.english else "корень из"
            if self.tokens and self.tokens[0] == "[":
                self.tokens.popleft()
                degree = self.read("]", depth + 1)
                root = f"root of degree {degree} of" if self.english else f"корень степени {degree} из"
            value = self.atom(depth + 1)
            if self.compound(value):
                ending = "end of root" if self.english else "конец подкоренного выражения"
                return f"{root} {value}, {ending}"
            return f"{root} {value}"
        if token in (r"\sum", "Σ", r"\int", "∫", r"\prod", "∏"):
            limits = {}
            while self.tokens and self.tokens[0] in ("_", "^"):
                index = self.tokens.popleft()
                limits[index] = self.atom(depth + 1)
            parts = [SYMBOLS[COMMANDS.get(token, token)][self.english]]
            if "_" in limits:
                parts.append(("from " if self.english else "от ") + limits["_"])
            if "^" in limits:
                parts.append(("to " if self.english else "до ") + limits["^"])
            return " ".join(parts)
        if token in ("^", "_"):
            value = self.atom(depth + 1)
            if not value:
                return ""
            if token == "_":
                if not self.english:
                    value = {"model": "модели", "pred": "прогноза", "data": "данных"}.get(value, value)
                return ("subscript " if self.english else "с индексом ") + value
            if value in ("2", "3"):
                return SYMBOLS["²" if value == "2" else "³"][self.english]
            if value in ("T", "тэ", "transposed", "транспонированная"):
                return "transposed" if self.english else "транспонированная"
            return ("to the power of " if self.english else "в степени ") + value
        if token in (r"\top", r"\intercal"):
            return "transposed" if self.english else "транспонированная"
        if token == r"\lim":
            return "limit" if self.english else "предел"
        if token in (r"\left", r"\right", r"\big", r"\bigl", r"\bigr", r"\quad", r"\qquad",
                     r"\displaystyle", r"\textstyle", "(", ")", "[", "]", "{", "}", "&", "$"):
            return ""
        token = COMMANDS.get(token, token)
        if token in FUNCTIONS:
            return token if self.english else FUNCTIONS[token]
        if token in SYMBOLS:
            return SYMBOLS[token][self.english]
        if token.startswith("\\"):
            self.unsupported = True
            return ""
        if NUMBER.fullmatch(token):
            return NUMBER.sub(lambda match: _decimal(match, self.english), token)
        if not self.english and len(token) == 1:
            return MATH_LETTERS.get(token, MATH_LETTERS.get(token.lower(), token))
        return token


def speak_math(text: str, english: bool) -> str:
    formula = _Math(text, english)
    result = formula.read()
    return FORMULA_IN_TEXT[english] if formula.unsupported else result


def normalize(text: str, language: str = "ru", *, preserve_english: bool = False) -> str:
    english = language == "en"
    text = re.sub(r"(?s)```.*?(?:```|$)|~~~.*?(?:~~~|$)|<svg\b.*?(?:</svg\s*>|$)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = UNICODE_INDEX.sub(lambda match: match[1] + "_{" + match[2].translate(SUBSCRIPT_TABLE) + "}", text)
    if MATH_SPAN.search(text):
        text = MATH_SPAN.sub(
            lambda match: (
                " " + speak_math(next(value for value in match.groups() if value is not None), english) + " "
            ),
            text,
        )
    inline = INLINE_MATH if MATH_COMMAND.search(text) else BARE_INDEX
    text = inline.sub(lambda match: f" {speak_math(match[0], english)} ", text)
    text = re.sub(
        r"\^\s*(?:\{([23])\}|([23])(?!\d))",
        lambda match: f" {SYMBOLS['²' if (match[1] or match[2]) == '2' else '³'][english]} ",
        text,
    )
    for symbol in ("π", "α", "β", "θ", "Σ", "²", "³", "×", "≤", "≥", "=", "≠", "∈", "∉"):
        text = text.replace(symbol, f" {SYMBOLS[symbol][english]} ")
    text = NUMBER.sub(lambda match: _decimal(match, english), text)
    text = ACRONYM.sub(lambda match: _acronym(match, english), text)
    if not english:
        text = TOKEN_INFLECTION.sub(lambda match: match[0][:2] + "\u0301" + match[0][2:], text)
        if not preserve_english:
            text = WORDS.sub(lambda match: TERM_PRONUNCIATION[match[0].casefold()], text)
    if english or not preserve_english:
        text = INITIALISM.sub(lambda match: _spell_initialism(match, english), text)
    if not english:
        text = INTEGER.sub(lambda match: ("минус " if match[1] else "") + _russian_integer(match[2]), text)
    text = " ".join(re.sub(r"[#`$*_{}|\[\]\\]", " ", text).split())
    if not english:
        text = STANDALONE_LETTER.sub(lambda match: MATH_LETTERS.get(match[0], MATH_LETTERS[match[0].lower()]), text)
    return re.sub(r"\s+([,.!?;:])", r"\1", text)


def russian_pronunciation(text: str, phonemes: Callable[[str], str] | None = None) -> str:
    spoken = normalize(text, "ru")

    def pronounce(match: re.Match) -> str:
        word = match[0]
        if phonemes and len(word) > 1 and not any(character.isdigit() for character in word):
            try:
                sounds = IPA_SOUND.findall(phonemes(word))
                if sounds:
                    return "".join(IPA_TO_CYRILLIC[sound] for sound in sounds)
            except (ImportError, OSError, RuntimeError, ValueError):
                pass
        return " ".join(INITIALISM_LETTERS.get(char.lower(), char) for char in word)

    return LATIN_WORD.sub(pronounce, spoken)
