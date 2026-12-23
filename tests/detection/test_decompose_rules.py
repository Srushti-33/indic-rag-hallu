"""T53 / D-044: decomposition rules for every language, from configs/detection/decompose.yaml."""

from pathlib import Path

import pytest
import yaml

from indichallu.detection.decompose import RULES, Rules, decompose, load_rules, rules_for
from indichallu.languages import load_languages

ROOT = Path(__file__).resolve().parents[2]
PROMPT_REVIEW = yaml.safe_load(
    (ROOT / "configs" / "generation" / "prompt_review.yaml").read_text("utf-8")
)
RULESET = load_rules()


def claims(answer, lang):
    out = decompose(answer, lang)
    for c in out:
        assert answer[c.start : c.end] == c.text  # offsets into the original answer
    return [c.text for c in out]


def test_every_language_has_rules_and_a_review_status():
    assert set(RULESET) == set(load_languages())
    assert RULESET["hi"].review == "approved"
    # D-037: no native reviewer -> whole sentences, as for their unreviewed prompts
    sentence_langs = {lg for lg, r in RULESET.items() if r.mode == "sentence"}
    assert sentence_langs == {"bn", "kn", "ml"}
    assert sentence_langs == {lg for lg, e in PROMPT_REVIEW.items() if e["status"] == "unreviewed"}
    assert all(RULESET[lg].review == "unreviewed" for lg in sentence_langs)
    assert all(r.review != "unreviewed" for r in RULESET.values() if r.mode == "split")


def test_hindi_words_are_unchanged_since_m0():
    """The M0/M1 results were produced with these words (D-024); moving them to the config
    must not change them."""
    hi = RULESET["hi"]
    assert hi.conjunctions == (
        "और", "तथा", "एवं", "लेकिन", "परंतु", "परन्तु", "किंतु", "किन्तु", "जबकि",
    )  # fmt: skip
    assert hi.leading_demonstratives == ("यह", "वह", "ये", "वे")


@pytest.mark.parametrize("lang", sorted(RULESET))
def test_rule_words_are_in_the_language_script(lang):
    first, last = load_languages()[lang].unicode_block
    for word in RULESET[lang].conjunctions + RULESET[lang].leading_demonstratives:
        assert all(first <= ord(ch) <= last for ch in word), (lang, word)


@pytest.mark.parametrize(
    "lang,answer,expected",
    [
        # "Pune is a city in Maharashtra and it has many colleges."
        (
            "mr",
            "पुणे हे शहर महाराष्ट्रात आहे आणि तेथे अनेक महाविद्यालये आहेत.",
            ["पुणे हे शहर महाराष्ट्रात आहे", "तेथे अनेक महाविद्यालये आहेत"],
        ),
        # "Ahmedabad is a big city of Gujarat and the Sabarmati river flows there."
        (
            "gu",
            "અમદાવાદ ગુજરાતનું મોટું શહેર છે અને ત્યાં સાબરમતી નદી વહે છે.",
            ["અમદાવાદ ગુજરાતનું મોટું શહેર છે", "ત્યાં સાબરમતી નદી વહે છે"],
        ),
        # "Amritsar is a big city of Punjab and Harmandir Sahib is there."
        (
            "pa",
            "ਅੰਮ੍ਰਿਤਸਰ ਪੰਜਾਬ ਦਾ ਵੱਡਾ ਨਗਰ ਹੈ ਅਤੇ ਉੱਥੇ ਹਰਿਮੰਦਰ ਸਾਹਿਬ ਹੈ।",
            ["ਅੰਮ੍ਰਿਤਸਰ ਪੰਜਾਬ ਦਾ ਵੱਡਾ ਨਗਰ ਹੈ", "ਉੱਥੇ ਹਰਿਮੰਦਰ ਸਾਹਿਬ ਹੈ"],
        ),
        # "Chennai is the capital of Tamil Nadu; moreover there are many colleges there."
        (
            "ta",
            "சென்னை தமிழ்நாட்டின் தலைநகரம் ஆகும் மேலும் அங்கு பல கல்லூரிகள் உள்ளன.",
            ["சென்னை தமிழ்நாட்டின் தலைநகரம் ஆகும்", "அங்கு பல கல்லூரிகள் உள்ளன"],
        ),
        # "Hyderabad is a big city and the Charminar is there."
        (
            "te",
            "హైదరాబాద్ పెద్ద నగరం గా ఉంది మరియు అక్కడ చార్మినార్ ఉంది.",
            ["హైదరాబాద్ పెద్ద నగరం గా ఉంది", "అక్కడ చార్మినార్ ఉంది"],
        ),
    ],
)
def test_split_languages_split_two_clauses(lang, answer, expected):
    assert claims(answer, lang) == expected


@pytest.mark.parametrize(
    "lang,answer",
    [
        ("mr", "राम आणि श्याम शाळेत गेले."),  # "Ram and Shyam went to school."
        ("gu", "રામ અને શ્યામ શાળાએ ગયા."),
        ("pa", "ਰਾਮ ਅਤੇ ਮੋਹਨ ਸਕੂਲ ਗਏ।"),
        ("ta", "நான் வந்தேன் மற்றும் அவர் போனார்."),  # "I came and he went": left side too short
        ("te", "రాము మరియు సీత బడికి వెళ్ళారు."),  # "Ramu and Sita went to school."
        # "Chennai is a big city and he came": the right side is two words plus "."
        ("ta", "சென்னை பெரிய நகரம் மற்றும் அவர் வந்தார்."),
        # "The raw materials for khadi are only cotton, silk and wool." (a stored M1 answer
        # that used to lose "ऊन हैं" as a separate two-word claim)
        ("hi", "खादी के लिए कच्चा माल केवल कपास, रेशम और ऊन हैं।"),
    ],
)
def test_a_short_noun_phrase_stays_whole(lang, answer):
    """Also covers sentence-final punctuation, which is not a word (CodeRabbit on #80)."""
    assert claims(answer, lang) == [answer.rstrip(".।")]


@pytest.mark.parametrize(
    "lang,answer,expected",
    [
        # "This scheme is run by the state government."
        ("mr", "ही योजना राज्य सरकार चालवते.", "योजना राज्य सरकार चालवते"),
        ("gu", "આ યોજના રાજ્ય સરકાર ચલાવે છે.", "યોજના રાજ્ય સરકાર ચલાવે છે"),
        ("pa", "ਇਹ ਯੋਜਨਾ ਰਾਜ ਸਰਕਾਰ ਚਲਾਉਂਦੀ ਹੈ।", "ਯੋਜਨਾ ਰਾਜ ਸਰਕਾਰ ਚਲਾਉਂਦੀ ਹੈ"),
        ("ta", "இந்த திட்டத்தை மாநில அரசு நடத்துகிறது.", "திட்டத்தை மாநில அரசு நடத்துகிறது"),
        ("te", "ఈ పథకాన్ని రాష్ట్ర ప్రభుత్వం నడుపుతుంది.", "పథకాన్ని రాష్ట్ర ప్రభుత్వం నడుపుతుంది"),
    ],
)
def test_a_leading_demonstrative_is_dropped(lang, answer, expected):
    assert claims(answer, lang) == [expected]


@pytest.mark.parametrize(
    "lang,answer,expected",
    [
        # "Kolkata is a big city and it has many colleges." -> one claim, not split
        (
            "bn",
            "কলকাতা একটি বড় শহর এবং সেখানে অনেক কলেজ আছে।",
            ["কলকাতা একটি বড় শহর এবং সেখানে অনেক কলেজ আছে"],
        ),
        # two sentences -> two claims; a ";" is not split either
        (
            "kn",
            "ಬೆಂಗಳೂರು ದೊಡ್ಡ ನಗರ; ಅಲ್ಲಿ ಅನೇಕ ಕಾಲೇಜುಗಳಿವೆ. ಅದು ಸರಿ.",
            ["ಬೆಂಗಳೂರು ದೊಡ್ಡ ನಗರ; ಅಲ್ಲಿ ಅನೇಕ ಕಾಲೇಜುಗಳಿವೆ", "ಅದು ಸರಿ"],
        ),
        (
            "ml",
            "കൊച്ചി വലിയ നഗരമാണ്. അവിടെ ധാരാളം കോളേജുകളുണ്ട്.",
            ["കൊച്ചി വലിയ നഗരമാണ്", "അവിടെ ധാരാളം കോളേജുകളുണ്ട്"],
        ),
    ],
)
def test_sentence_languages_keep_whole_sentences(lang, answer, expected):
    assert claims(answer, lang) == expected


@pytest.mark.parametrize(
    ("lang", "answer", "expected"),
    [
        # a real Qwen answer (hi, val): the closing quote after the sentence end was a claim
        (
            "hi",
            'बाबासाहब आम्बेडकर का मानना था कि "धर्म मनुष्य के लिए हैं। "',
            ['बाबासाहब आम्बेडकर का मानना था कि "धर्म मनुष्य के लिए हैं'],
        ),
        ("hi", "यह योजना राज्य सरकार चलाती है। ”", ["योजना राज्य सरकार चलाती है"]),
        ("mr", 'ही योजना राज्य सरकार चालवते. "', ["योजना राज्य सरकार चालवते"]),
        # a number alone is a claim; only text with no letter, mark or digit is dropped
        ("hi", "यह योजना राज्य सरकार चलाती है। 21", ["योजना राज्य सरकार चलाती है", "21"]),
    ],
)
def test_a_piece_with_no_letter_or_digit_is_not_a_claim(lang, answer, expected):
    assert [c.text for c in decompose(answer, lang)] == expected


@pytest.mark.parametrize(
    ("lang", "answer", "expected"),
    [
        ("hi", "21", ["21"]),  # a number alone is a claim
        ("hi", "के", ["के"]),  # a letter with its vowel sign (a combining mark) is kept
        ("hi", "क्", ["क्"]),  # a consonant with a virama: letter and mark
        ("hi", "\u093e", ["\u093e"]),  # a vowel sign alone: a mark, not punctuation
    ],
)
def test_pieces_made_of_letters_marks_or_numbers_are_kept(lang, answer, expected):
    assert [c.text for c in decompose(answer, lang)] == expected


@pytest.mark.parametrize("answer", ['"', "। ।", "... !", "“ ”", ""])
def test_an_answer_with_no_letter_or_digit_has_no_claims(answer):
    assert decompose(answer, "hi") == []


# D-070's list guard, which no language uses since D-077; measure_claim_cuts.py compares with it
LIST_GUARD = Rules(
    "split",
    RULESET["hi"].conjunctions,
    RULESET["hi"].leading_demonstratives,
    list_guard=("और", "तथा", "एवं"),
)


def test_no_language_uses_the_list_guard():
    assert not any(rules.list_guard for rules in RULESET.values())


@pytest.mark.parametrize(
    "answer",
    [
        # real val answers (Qwen / Llama, hi): a list was cut in two before D-070
        "बौद्ध धर्म प्रज्ञा, करुणा और समता के तीन सिद्धांतों को जोड़ता है।",
        "खादी कपड़ा बनाने के लिए कच्चे मालों का उपयोग कास्प, रेशम और ऊन किया जाता है।",
        "सिंधु घाटी के लोग प्रमुख रूप से गेंहू, जौ, राई, मटर और ज्वार आदि अनाज उपजाते थे।",
        "प्रधानमंत्री नेहरू, कैबिनेट और कुछ अन्य कांग्रेसी नेताओं ने हिंदू कोड बिल का समर्थन किया था।",
        # the other "and" words
        "बौद्ध धर्म प्रज्ञा, करुणा तथा समता के तीन सिद्धांतों को जोड़ता है।",
        "बौद्ध धर्म प्रज्ञा, करुणा एवं समता के तीन सिद्धांतों को जोड़ता है।",
        # a bracketed or quoted item is one word, not three (CodeRabbit on #150)
        "यहाँ गेहूँ, (जौ) और चावल की खेती होती है।",
        "यहाँ गेहूँ, \u201cजौ\u201d और चावल की खेती होती है।",
        "यहाँ (गेहूँ), जौ और चावल की खेती होती है।",
    ],
)
def test_a_list_before_and_is_not_cut_in_hindi(answer):
    whole = [answer.rstrip("।")]
    assert [c.text for c in decompose(answer, "hi", LIST_GUARD)] == whole
    assert [c.text for c in decompose(answer, "hi")] == whole  # the verb cut keeps it too


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        # a clause before the comma-separated part: more than two words after the last comma
        (
            "राम ने आम खाया, फिर वह घर गया और उसने खाना खाया।",
            ["राम ने आम खाया, फिर वह घर गया", "उसने खाना खाया"],
        ),
        # a comma right before "और": nothing after the last comma, so not a list
        (
            "उसने खाना बनाया, और बच्चे स्कूल गए।",
            ["उसने खाना बनाया", "बच्चे स्कूल गए"],
        ),
        # no comma: the same sentence is cut as before
        ("राम ने आम खाया और श्याम ने केला खाया।", ["राम ने आम खाया", "श्याम ने केला खाया"]),
        # "but" words are never guarded
        (
            "यहाँ आम, केले मिलते हैं लेकिन वहाँ सेब मिलते हैं।",
            ["यहाँ आम, केले मिलते हैं", "वहाँ सेब मिलते हैं"],
        ),
        ("यहाँ आम, केले जबकि वहाँ सेब मिलते हैं।", ["यहाँ आम, केले", "वहाँ सेब मिलते हैं"]),
    ],
)
def test_the_list_guard_leaves_clauses_alone(answer, expected):
    assert [c.text for c in decompose(answer, "hi", LIST_GUARD)] == expected


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        # a thousands separator is not a list comma (review of #150), in Latin and Devanagari digits
        (
            "योजना की राशि 1,000 और आवेदक की आयु 21 वर्ष होनी चाहिए।",
            ["योजना की राशि 1,000", "आवेदक की आयु 21 वर्ष होनी चाहिए"],
        ),
        (
            "योजना की राशि १,००,००० और आवेदक की आयु २१ वर्ष होनी चाहिए।",
            ["योजना की राशि १,००,०००", "आवेदक की आयु २१ वर्ष होनी चाहिए"],
        ),
    ],
)
def test_a_comma_inside_a_number_is_not_a_list(answer, expected):
    assert [c.text for c in decompose(answer, "hi", LIST_GUARD)] == expected


def test_a_known_miss_a_two_word_clause_after_the_comma_looks_like_a_list_item():
    """D-070: not wanted, but a rule that cannot see verbs cannot tell it from a list."""
    answer = "योजना शुरू हुई, सरकार देगी और आवेदक की आयु 21 वर्ष होनी चाहिए।"
    assert [c.text for c in decompose(answer, "hi", LIST_GUARD)] == [answer.rstrip("।")]


def test_a_known_miss_an_earlier_comma_still_makes_a_number_clause_look_like_a_list_item():
    """D-070: the rule skips the comma in 1,000, but the comma before it counts."""
    answer = "आवेदन शुल्क, राशि 1,000 और आवेदक की आयु 21 वर्ष होनी चाहिए।"
    assert [c.text for c in decompose(answer, "hi", LIST_GUARD)] == [answer.rstrip("।")]


@pytest.mark.parametrize(
    "answer",
    [
        # comma lists; the first and third are real val answers, the second is the reviewer's (#160)
        "नागपूर शहर नाग नदी, पिवळी नदी आणि पोरा नदीने जोडले आहे.",
        "शेतकरी शेतात गहू, ज्वारी आणि बाजरी यांची लागवड करतात.",
        "नागपुरातील शाळा मराठी, इंग्रजी व हिंदी माध्यमातून शिक्षण मिळते.",
        # pairs without a comma, which a list guard cannot see
        "मानवी शरीराला प्रथिने व जीवनसत्त्वे आवश्यक असतात.",
        "लाल किल्ला हे कौशल्य आणि सामर्थ्याचे प्रतीक आहे.",
        "राष्ट्रपती भवनात ४ मजले आणि ३४० खोल्या आहेत.",
        # nouns that end like a verb
        "या सभेला पक्षाचे नेते आणि त्यांचे कार्यकर्ते आले.",
        "येथे चांगले रुंद रस्ते व मोठ्या इमारती आहेत.",
        "या विषयावर अनेक मते आणि विविध विचार आज चर्चिले जातात.",
        "शेतकरी आता सेंद्रिय खते आणि रासायनिक कीटकनाशके वापरतात.",
        "त्यांनी अनेक लोकप्रिय गीते आणि जुन्या लोककथा लिहिल्या.",
        "या कथा प्रामुख्याने महाभारतात आणि इतर प्राचीन ग्रंथांमध्ये आढळतात.",
        "अशी वनस्पती उंच पर्वतात आणि थंड प्रदेशात वाढते.",
        "या सभेला मोठे राष्ट्रनेते आणि अनेक सामान्य नागरिक आले.",
        "फॉर्मवर अर्जदाराचे कायमचे पत्ते आणि संपर्क क्रमांक नमूद केले आहेत.",
    ],
)
def test_marathi_lists_and_pairs_are_not_cut(answer):
    assert [c.text for c in decompose(answer, "mr")] == [answer.rstrip(".")]


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (  # a listed form; a real val answer
            "राष्ट्रपती भवनात ४ मजले आहेत आणि ३४० खोल्या आहेत.",
            ["राष्ट्रपती भवनात ४ मजले आहेत", "३४० खोल्या आहेत"],
        ),
        (  # an ending (फिरते), with a comma after the verb
            "पृथ्वी सूर्याभोवती फिरते, व चंद्र पृथ्वीभोवती फिरतो.",
            ["पृथ्वी सूर्याभोवती फिरते", "चंद्र पृथ्वीभोवती फिरतो"],
        ),
        (  # the verb in quotation marks
            "त्यांनी सांगितले की “काम पूर्ण झाले” आणि सर्व लोक घरी गेले.",
            ["त्यांनी सांगितले की “काम पूर्ण झाले”", "सर्व लोक घरी गेले"],
        ),
        (
            "सरकारने नव्या योजना हाती घेतल्या आणि जुन्या योजना बंद केल्या.",
            ["सरकारने नव्या योजना हाती घेतल्या", "जुन्या योजना बंद केल्या"],
        ),
        (  # "but" is not in verb_cut, so it cuts after any word
            "तेथे मोठे कारखाने परंतु येथे फक्त शेती आहे.",
            ["तेथे मोठे कारखाने", "येथे फक्त शेती आहे"],
        ),
    ],
)
def test_marathi_clauses_are_cut_after_a_verb(answer, expected):
    segments = decompose(answer, "mr")
    assert [c.text for c in segments] == expected
    assert all(c.text == answer[c.start : c.end] for c in segments)


def test_a_known_miss_a_past_tense_verb_that_is_not_listed():
    """D-073: not wanted; -ली also ends nouns (दिल्ली), so only listed past forms count."""
    answer = "ही मोठी लढाई उत्तर भारतात घडली आणि तिचे वर्णन ग्रंथात आहे."
    assert len(decompose(answer, "mr")) == 1


def test_the_verb_cut_languages():
    assert {lang for lang, rules in RULESET.items() if rules.verb_cut} == {"hi", "mr"}
    assert RULESET["mr"].verb_cut == ("आणि", "व", "तसेच")  # never परंतु / परन्तु
    assert RULESET["hi"].verb_cut == ("और", "तथा", "एवं")  # never लेकिन, परंतु, किंतु, जबकि
    assert RULESET["mr"].review == "pending"


@pytest.mark.parametrize(
    "answer",
    [
        # real val answers that the list guard still cut: pairs without a comma
        "ब्राह्मण धर्म में शिव और वरुण की पूजा अधिक प्रचलित थी।",
        "प्रणव मुखर्जी ने सार्क मन्त्रिपरिषद सम्मेलन की अध्यक्षता मई और नवम्बर 1995 के बीच की थी।",
        "इनके अलावा तिल और सरसों भी उपजाते थे।",
        # words that look like a verb and are not in the list: "for", "while doing"
        "यह योजना गरीब किसानों के लिए और छोटे व्यापारियों के लिए है।",
        "वे खेतों में काम करते हुए और गीत गाते हुए घर लौटे।",
    ],
)
def test_hindi_pairs_are_not_cut(answer):
    assert len(decompose(answer, "hi")) == 1


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (  # real val answers
            "हर्षवर्धन ने शशांक के खिलाफ युद्ध किया और उन्हें पराजित कर लिया।",
            ["हर्षवर्धन ने शशांक के खिलाफ युद्ध किया", "उन्हें पराजित कर लिया"],
        ),
        (
            "मेगस्थनीज के अनुसार राजा नहीं सोता था और दिनभर न्याय और शासन के अन्य कार्यों के लिए "
            "दरबार में रहता था।",
            [
                "मेगस्थनीज के अनुसार राजा नहीं सोता था",
                "दिनभर न्याय और शासन के अन्य कार्यों के लिए दरबार में रहता था",
            ],
        ),
        (  # की as "did"
            "अशोक ने बौद्ध धर्म की स्थापना की और शस्त्र त्याग दिए।",
            ["अशोक ने बौद्ध धर्म की स्थापना की", "शस्त्र त्याग दिए"],
        ),
        (
            "सरकार किसानों को बीज देगी और बैंक उन्हें ऋण देंगे।",
            ["सरकार किसानों को बीज देगी", "बैंक उन्हें ऋण देंगे"],
        ),
        (  # ढ़ typed as one character; the lists hold the NFC form
            "दोनों देशों के बीच तनाव ब\u095dा और युद्ध शुरू हो गया।",
            ["दोनों देशों के बीच तनाव ब\u095dा", "युद्ध शुरू हो गया"],
        ),
        (  # "but" words cut after any word
            "यहाँ बड़े बड़े कारखाने लेकिन वहाँ सिर्फ खेती है।",
            ["यहाँ बड़े बड़े कारखाने", "वहाँ सिर्फ खेती है"],
        ),
    ],
)
def test_hindi_clauses_are_cut_after_a_verb(answer, expected):
    segments = decompose(answer, "hi")
    assert [c.text for c in segments] == expected
    assert all(c.text == answer[c.start : c.end] for c in segments)


@pytest.mark.parametrize(
    ("answer", "first"),
    [
        ("यह संस्था बिहार के पटना, गया और भागलपुर क्षेत्र में काम करती है।", "गया"),  # the city
        ("राज्य सरकार की और केंद्र सरकार की जिम्मेदारियाँ अलग हैं।", "की"),  # "of"
    ],
)
def test_a_known_wrong_cut_after_a_word_that_is_also_a_verb(answer, first):
    """D-077: not wanted; before an and-word these are nearly always verbs."""
    claims = decompose(answer, "hi")
    assert len(claims) == 2 and claims[0].text.endswith(first)


def test_a_known_miss_a_hindi_verb_that_is_not_listed():
    """D-077: not wanted; the lists hold common verbs only."""
    answer = "उन्होंने उस साल चुनाव जीता और वे प्रधानमंत्री बने।"
    assert len(decompose(answer, "hi")) == 1


def test_decompose_takes_other_rules_to_compare():
    answer = "मानवी शरीराला प्रथिने व जीवनसत्त्वे आवश्यक असतात."
    assert len(decompose(answer, "mr", Rules("split", ("व",)))) == 2


def test_a_language_missing_from_the_config_gets_whole_sentences():
    assert rules_for("or") == Rules("sentence")  # Odia: not in scope, no rules


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"mode": "words"}, "mode must be"),
        ({"mode": "split"}, "needs conjunctions"),
        ({"mode": "sentence", "conjunctions": ("और",)}, "has no conjunctions"),
        ({"mode": "split", "conjunctions": ("और फिर",)}, "one NFC word"),
        ({"mode": "split", "conjunctions": ("और",), "review": "done"}, "review status"),
        (
            {"mode": "split", "conjunctions": ("और",), "list_guard": ("तथा",)},
            "must be conjunctions",
        ),
        ({"mode": "sentence", "list_guard": ("और",)}, "only a 'split' language"),
        ({"mode": "split", "conjunctions": ("और",), "list_item_tokens": 0}, "at least 1"),
        ({"mode": "sentence", "verb_cut": ("व",), "verb_forms": ("आहे",)}, "has a verb cut"),
        (
            {"mode": "split", "conjunctions": ("व",), "verb_cut": ("आणि",), "verb_forms": ("आहे",)},
            "verb_cut words must be",
        ),
        ({"mode": "split", "conjunctions": ("व",), "verb_cut": ("व",)}, "needs verb forms"),
        ({"mode": "split", "conjunctions": ("व",), "verb_forms": ("आहे",)}, "need verb_cut"),
        (
            {
                "mode": "split",
                "conjunctions": ("व",),
                "verb_cut": ("व",),
                "list_guard": ("व",),
                "verb_forms": ("आहे",),
            },
            "not in both",
        ),
        (
            {
                "mode": "split",
                "conjunctions": ("व",),
                "verb_cut": ("व",),
                "verb_forms": ("आहे",),
                "verb_endings": ("ते",),
                "not_verbs": ("कला",),
            },
            "one of the verb endings",
        ),
        (
            {
                "mode": "split",
                "conjunctions": ("व",),
                "verb_cut": ("व",),
                "verb_forms": ("होते",),
                "verb_endings": ("ते",),
                "not_verbs": ("होते",),
            },
            "in verb_forms or in not_verbs",
        ),
    ],
)
def test_invalid_rules_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Rules(**kwargs)


def test_the_config_file_is_the_one_in_the_repository():
    assert RULES == ROOT / "configs" / "detection" / "decompose.yaml"


@pytest.mark.parametrize(
    ("block", "message"),
    [
        ("list_guard:\n  words: [और]\n  max_item_tokens: true\n", "must be an integer"),
        ("list_guard:\n  words: [और]\n  max_item_tokens: '2'\n", "must be an integer"),
        ("list_guard:\n  words: [और, और]\n", "without repeats"),
        ("list_guard:\n  words: और\n", "without repeats"),
        ("list_guard:\n  word: [और]\n", "only 'words' and 'max_item_tokens'"),
        ("list_guard: [और]\n", "only 'words' and 'max_item_tokens'"),
        ("verb_cut: [और]\n", "verb_cut must hold only"),
        ("verb_cut:\n  words: [और]\n  verbs: [है]\n", "verb_cut must hold only"),
        ("verb_cut: {}\n", "verb_cut needs words"),
        ("verb_cut:\n  forms: [है]\n", "verb_cut needs words"),
        ("verb_cut:\n  words: और\n", "list of words without repeats"),
        ("verb_cut:\n  words: [और]\n  forms: [है, है]\n", "list of words without repeats"),
        ("verb_cut:\n  words: [और]\n  forms: [1]\n", "list of words without repeats"),
    ],
)
def test_a_malformed_list_guard_block_is_rejected(tmp_path, block, message):
    path = tmp_path / "rules.yaml"
    path.write_text(
        "hi:\n  mode: split\n  conjunctions: [और]\n  leading_demonstratives: []\n"
        + "  "
        + block.replace("\n", "\n  ").rstrip(" "),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=message):
        load_rules.__wrapped__(str(path))


def test_an_empty_list_guard_block_is_the_same_as_none(tmp_path):
    path = tmp_path / "rules.yaml"
    path.write_text("hi:\n  mode: split\n  conjunctions: [और]\n  list_guard:\n", encoding="utf-8")
    assert load_rules.__wrapped__(str(path))["hi"].list_guard == ()


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (
            "मुंबई ही महाराष्ट्राची राजधानी आहे आणि नागपूर ही महाराष्ट्राची उपराजधानी आहे.",
            ["मुंबई ही महाराष्ट्राची राजधानी आहे", "नागपूर ही महाराष्ट्राची उपराजधानी आहे"],
        ),
        (
            "पृथ्वी सूर्याभोवती फिरते व चंद्र पृथ्वीभोवती फिरतो.",
            ["पृथ्वी सूर्याभोवती फिरते", "चंद्र पृथ्वीभोवती फिरतो"],
        ),
        (
            "सूर्य पूर्व दिशेला उगवतो आणि सूर्य पश्चिम दिशेला मावळतो.",
            ["सूर्य पूर्व दिशेला उगवतो", "सूर्य पश्चिम दिशेला मावळतो"],
        ),
        (
            "आई आणि बाबा घरी आले.",
            ["आई आणि बाबा घरी आले"],
        ),
    ],
)
def test_marathi_native_review_examples(answer, expected):
    """D-044 / #147: correctly handled examples validated during the Marathi review."""
    assert claims(answer, "mr") == expected
