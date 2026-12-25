"""TextVQA answer normalization and ten-annotation consensus scoring."""

from collections import Counter, defaultdict
import re


class EvalAIAnswerProcessor:
    """TextVQA/MMF normalization used by the existing baseline evaluator."""

    CONTRACTIONS = {
        "aint": "ain't", "arent": "aren't", "cant": "can't",
        "couldve": "could've", "couldnt": "couldn't", "couldn'tve": "couldn't've",
        "couldnt've": "couldn't've", "didnt": "didn't", "doesnt": "doesn't",
        "dont": "don't", "hadnt": "hadn't", "hadnt've": "hadn't've",
        "hadn'tve": "hadn't've", "hasnt": "hasn't", "havent": "haven't",
        "hed": "he'd", "hed've": "he'd've", "he'dve": "he'd've",
        "hes": "he's", "howd": "how'd", "howll": "how'll", "hows": "how's",
        "Id've": "I'd've", "I'dve": "I'd've", "Im": "I'm", "Ive": "I've",
        "isnt": "isn't", "itd": "it'd", "itd've": "it'd've",
        "it'dve": "it'd've", "itll": "it'll", "let's": "let's",
        "maam": "ma'am", "mightnt": "mightn't", "mightnt've": "mightn't've",
        "mightn'tve": "mightn't've", "mightve": "might've", "mustnt": "mustn't",
        "mustve": "must've", "neednt": "needn't", "notve": "not've",
        "oclock": "o'clock", "oughtnt": "oughtn't", "ow's'at": "'ow's'at",
        "'ows'at": "'ow's'at", "'ow'sat": "'ow's'at", "shant": "shan't",
        "shed've": "she'd've", "she'dve": "she'd've", "she's": "she's",
        "shouldve": "should've", "shouldnt": "shouldn't",
        "shouldnt've": "shouldn't've", "shouldn'tve": "shouldn't've",
        "somebody'd": "somebodyd", "somebodyd've": "somebody'd've",
        "somebody'dve": "somebody'd've", "somebodyll": "somebody'll",
        "somebodys": "somebody's", "someoned": "someone'd",
        "someoned've": "someone'd've", "someone'dve": "someone'd've",
        "someonell": "someone'll", "someones": "someone's",
        "somethingd": "something'd", "somethingd've": "something'd've",
        "something'dve": "something'd've", "somethingll": "something'll",
        "thats": "that's", "thered": "there'd", "thered've": "there'd've",
        "there'dve": "there'd've", "therere": "there're", "theres": "there's",
        "theyd": "they'd", "theyd've": "they'd've", "they'dve": "they'd've",
        "theyll": "they'll", "theyre": "they're", "theyve": "they've",
        "twas": "'twas", "wasnt": "wasn't", "wed've": "we'd've",
        "we'dve": "we'd've", "weve": "we've", "werent": "weren't",
        "whatll": "what'll", "whatre": "what're", "whats": "what's",
        "whatve": "what've", "whens": "when's", "whered": "where'd",
        "wheres": "where's", "whereve": "where've", "whod": "who'd",
        "whod've": "who'd've", "who'dve": "who'd've", "wholl": "who'll",
        "whos": "who's", "whove": "who've", "whyll": "why'll",
        "whyre": "why're", "whys": "why's", "wont": "won't",
        "wouldve": "would've", "wouldnt": "wouldn't",
        "wouldnt've": "wouldn't've", "wouldn'tve": "wouldn't've",
        "yall": "y'all", "yall'll": "y'all'll", "y'allll": "y'all'll",
        "yall'd've": "y'all'd've", "y'alld've": "y'all'd've",
        "y'all'dve": "y'all'd've", "youd": "you'd", "youd've": "you'd've",
        "you'dve": "you'd've", "youll": "you'll", "youre": "you're",
        "youve": "you've",
    }
    NUMBER_MAP = {
        "none": "0", "zero": "0", "one": "1", "two": "2", "three": "3",
        "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
        "nine": "9", "ten": "10",
    }
    ARTICLES = {"a", "an", "the"}
    PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")
    COMMA_STRIP = re.compile(r"(?<=\d)(\,)+(?=\d)")
    PUNCTUATIONS = [
        ";", "/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\",
        "_", "-", ">", "<", "@", "`", ",", "?", "!",
    ]

    def __call__(self, item: str) -> str:
        item = item.lower().replace(",", "").replace("?", "").replace("'s", " 's").strip()
        item = item.replace("\n", " ").replace("\t", " ").strip()
        output = item
        for punctuation in self.PUNCTUATIONS:
            if (punctuation + " " in item or " " + punctuation in item) or self.COMMA_STRIP.search(item):
                output = output.replace(punctuation, "")
            else:
                output = output.replace(punctuation, " ")
        output = self.PERIOD_STRIP.sub("", output)
        words = []
        for word in output.lower().split():
            mapped = self.NUMBER_MAP.get(word, word)
            if mapped not in self.ARTICLES:
                words.append(self.CONTRACTIONS.get(mapped, mapped))
        return " ".join(words)


ANSWER_PROCESSOR = EvalAIAnswerProcessor()


def textvqa_score(prediction: str, answers: list[str]) -> float:
    if len(answers) != 10 or not all(isinstance(answer, str) for answer in answers):
        raise ValueError("TextVQA scoring requires exactly ten string answers")
    if not any(answer.strip() for answer in answers):
        raise ValueError("TextVQA answers are all blank")
    pred = ANSWER_PROCESSOR(prediction)
    normalized = [ANSWER_PROCESSOR(answer) for answer in answers]
    matches = sum(answer == pred for answer in normalized)
    return sum(
        min(1.0, (matches - int(answer == pred)) / 3.0)
        for answer in normalized
    ) / 10.0


def majority_target(answers: list[str], normalize) -> dict:
    buckets = defaultdict(list)
    for raw in answers:
        clean = normalize(raw)
        if clean:
            buckets[clean].append(raw.strip())

    if not buckets:
        # Punctuation or article-only answers can become empty in MMF.
        # Keep a nonblank original answer as a valid teacher-forcing target.
        raw_votes = Counter(answer.strip() for answer in answers if answer.strip())
        target, count = raw_votes.most_common(1)[0]
        return {"target_answer": target, "target_answer_votes": count,
                "target_answer_tie": sum(n == count for n in raw_votes.values()) > 1,
                "target_answer_raw_fallback": True}

    # dict and Counter preserve insertion order, so ties use the first annotation.
    winning = max(buckets, key=lambda clean: len(buckets[clean]))
    variants = Counter(buckets[winning])
    count = len(buckets[winning])
    return {"target_answer": variants.most_common(1)[0][0], "target_answer_votes": count,
            "target_answer_tie": sum(len(group) == count for group in buckets.values()) > 1,
            "target_answer_raw_fallback": False}
