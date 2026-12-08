"""Scoring rules used for the main-table experiments."""

import difflib
import re


contractions = {"aint": "ain't", "arent": "aren't", "cant": "can't", "couldve": "could've", "couldnt": "couldn't", \
                        "couldn'tve": "couldn't've", "couldnt've": "couldn't've", "didnt": "didn't", "doesnt": "doesn't", "dont": "don't", "hadnt": "hadn't", \
                        "hadnt've": "hadn't've", "hadn'tve": "hadn't've", "hasnt": "hasn't", "havent": "haven't", "hed": "he'd", "hed've": "he'd've", \
                        "he'dve": "he'd've", "hes": "he's", "howd": "how'd", "howll": "how'll", "hows": "how's", "Id've": "I'd've", "I'dve": "I'd've", \
                        "Im": "I'm", "Ive": "I've", "isnt": "isn't", "itd": "it'd", "itd've": "it'd've", "it'dve": "it'd've", "itll": "it'll", "let's": "let's", \
                        "maam": "ma'am", "mightnt": "mightn't", "mightnt've": "mightn't've", "mightn'tve": "mightn't've", "mightve": "might've", \
                        "mustnt": "mustn't", "mustve": "must've", "neednt": "needn't", "notve": "not've", "oclock": "o'clock", "oughtnt": "oughtn't", \
                        "ow's'at": "'ow's'at", "'ows'at": "'ow's'at", "'ow'sat": "'ow's'at", "shant": "shan't", "shed've": "she'd've", "she'dve": "she'd've", \
                        "she's": "she's", "shouldve": "should've", "shouldnt": "shouldn't", "shouldnt've": "shouldn't've", "shouldn'tve": "shouldn't've", \
                        "somebody'd": "somebodyd", "somebodyd've": "somebody'd've", "somebody'dve": "somebody'd've", "somebodyll": "somebody'll", \
                        "somebodys": "somebody's", "someoned": "someone'd", "someoned've": "someone'd've", "someone'dve": "someone'd've", \
                        "someonell": "someone'll", "someones": "someone's", "somethingd": "something'd", "somethingd've": "something'd've", \
                        "something'dve": "something'd've", "somethingll": "something'll", "thats": "that's", "thered": "there'd", "thered've": "there'd've", \
                        "there'dve": "there'd've", "therere": "there're", "theres": "there's", "theyd": "they'd", "theyd've": "they'd've", \
                        "they'dve": "they'd've", "theyll": "they'll", "theyre": "they're", "theyve": "they've", "twas": "'twas", "wasnt": "wasn't", \
                        "wed've": "we'd've", "we'dve": "we'd've", "weve": "we've", "werent": "weren't", "whatll": "what'll", "whatre": "what're", \
                        "whats": "what's", "whatve": "what've", "whens": "when's", "whered": "where'd", "wheres": "where's", "whereve": "where've", \
                        "whod": "who'd", "whod've": "who'd've", "who'dve": "who'd've", "wholl": "who'll", "whos": "who's", "whove": "who've", "whyll": "why'll", \
                        "whyre": "why're", "whys": "why's", "wont": "won't", "wouldve": "would've", "wouldnt": "wouldn't", "wouldnt've": "wouldn't've", \
                        "wouldn'tve": "wouldn't've", "yall": "y'all", "yall'll": "y'all'll", "y'allll": "y'all'll", "yall'd've": "y'all'd've", \
                        "y'alld've": "y'all'd've", "y'all'dve": "y'all'd've", "youd": "you'd", "youd've": "you'd've", "you'dve": "you'd've", \
                        "youll": "you'll", "youre": "you're", "youve": "you've"}


manualMap    = { 'none': '0', 'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5', 'six': '6', 'seven': '7', 'eight': '8', 'nine': '9', 'ten': '10'}


articles     = ['a', 'an', 'the']


periodStrip  = re.compile(r"(?!<=\d)(\.)(?!\d)")


commaStrip   = re.compile(r"(\d)(\,)(\d)")


punct        = [';', r"/", '[', ']', '"', '{', '}', '(', ')', '=', '+', '\\', '_', '-', '>', '<', '@', '`', ',', '?', '!']


def processPunctuation(inText):
    outText = inText
    for p in punct:
        if (p + ' ' in inText or ' ' + p in inText) or (re.search(commaStrip, inText) != None):
            outText = outText.replace(p, '')
        else:
            outText = outText.replace(p, ' ')
    outText = periodStrip.sub("", outText, re.UNICODE)
    return outText


def processDigitArticle(inText):
    outText = []
    tempText = inText.lower().split()
    for word in tempText:
        word = manualMap.setdefault(word, word)
        if word not in articles:
            outText.append(word)
        else:
            pass
    for wordId, word in enumerate(outText):
        if word in contractions:
            outText[wordId] = contractions[word]
    outText = ' '.join(outText)
    return outText


def process_text(text):
    text = processPunctuation(text)
    text = processDigitArticle(text)
    return text


def str_simi(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


def match_mcq(ans, candidates):
    simis = [str_simi(ans, c) for c in candidates]
    return candidates[simis.index(max(simis))]


def get_index(ans, candidates):
    simis = [str_simi(ans, c) for c in candidates]
    return simis.index(max(simis))


def parse_vstar_options(question):
    options = {}
    for line in question.splitlines():
        match = re.match(r"^\s*\(([A-Da-d])\)\s*(.*?)\s*$", line)
        if match:
            options[match.group(1).upper()] = match.group(2).strip()
    return options


def normalize_vstar_answer(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def match_vstar_answer(pred, question):
    pred = str(pred).strip()
    letter_match = re.match(r"^\s*\(?([A-Da-d])\)?\s*(?:[\).:]|$)", pred)
    if letter_match:
        return letter_match.group(1).upper()

    letter_match = re.search(
        r"\boption\s*([A-Da-d])\b|\banswer\s*(?:is|:)\s*([A-Da-d])\b|\(([A-Da-d])\)",
        pred,
        re.IGNORECASE,
    )
    if letter_match:
        return next(group for group in letter_match.groups() if group).upper()

    options = parse_vstar_options(question)
    if not options:
        candidates = question.split("\n")[1:-1]
        return "ABCD"[get_index(pred, candidates)]

    pred_norm = normalize_vstar_answer(pred)
    for letter, option in options.items():
        if pred_norm == normalize_vstar_answer(option):
            return letter
    for letter, option in options.items():
        option_norm = normalize_vstar_answer(option)
        if option_norm and (option_norm in pred_norm or pred_norm in option_norm):
            return letter

    return max(
        options,
        key=lambda letter: str_simi(pred_norm, normalize_vstar_answer(options[letter])),
    )


def score_docvqa(data, pred):
    def normalize_docvqa_text(text):
        text = str(text).strip().lower()
        text = re.sub(r"\s+", " ", text)
        return text

    pred_norm = normalize_docvqa_text(pred)
    answers = [normalize_docvqa_text(answer) for answer in data["labels"]]
    return 100 if sum([pred_norm in answer or answer in pred_norm for answer in answers]) > 0 else 0


def score_pope(data, pred):
    pred_answer = match_mcq(pred, ["yes", "no"])
    return 100 if pred_answer == data["labels"] else 0


def score_vstar(data, pred):
    pred_answer = match_vstar_answer(pred, data["question"])
    labels = [str(label).strip().upper() for label in data["labels"]]
    return 100 if pred_answer in labels else 0


def process_text_attwarp_style(text):
    text = str(text).lower()
    text = re.sub(r"no\s*\.\s*(\d+)", r"no \1", text)
    text = re.sub(r"no\s+(\d+)", r"no \1", text)
    text = re.sub(r"number\s*\.\s*(\d+)", r"number \1", text)
    text = re.sub(r"number\s+(\d+)", r"number \1", text)
    return process_text(text)


def textvqa_threshold_score(record, pred, threshold):
    pred_norm = process_text_attwarp_style(pred)
    labels = [process_text_attwarp_style(label) for label in record.get("labels", [])]
    same_num = sum(1 for label in labels if pred_norm == label)
    return 100.0 if same_num >= threshold else 0.0


def score_prediction(dataset, record, answer):
    if dataset == 'textvqa':
        return textvqa_threshold_score(record, answer, 1)
    scorers = {
        'docvqa': score_docvqa,
        'pope': score_pope,
        'vstar': score_vstar,
    }
    return scorers[dataset](record, answer)
