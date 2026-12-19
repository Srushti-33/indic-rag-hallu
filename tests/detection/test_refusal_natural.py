"""D-063: refusal patterns widened on T56's val answers (hi, bn, mr, kn).

The positive sentences are real model answers from the T56 val runs (Qwen3-4B, Qwen2.5-7B and
Llama-3.1-8B), each one a hedge that the first, provisional patterns missed. STILL_CLAIMS are
real answers too: they mention the passages or a missing item but still state something, so
they must stay claims. CONSTRUCTED are written by hand to pin down the limits of each pattern.
"""

import pytest

from indichallu.detection.refusal import is_refusal_sentence, refusal_sentences

HEDGES = [
    # hi: "no mention" without one of the old key nouns, "not given/found", conclusions
    ("hi", "दिए गए अनुच्छेदों में चीनी यात्री जुआनज़ांग भारत कब आए थे इसका कोई जिक्र नहीं है।"),
    ("hi", "दिए गए अनुच्छेदों में एशिया का सबसे बड़ा रेलवे स्टेशन का नाम नहीं दिया गया है।"),
    ("hi", "दिए गए अनुच्छेदों में केशवस्वामी द्वारा बनाए गए शब्दकोश का नाम नहीं मिलता है।"),
    ("hi", "अनुच्छेदों में इस प्रश्न का उत्तर नहीं है।"),
    ("hi", "प्रश्न अनुच्छेदों से नहीं है।"),
    ("hi", "अतः उत्तर नहीं दिया जा सकता।"),
    ("hi", "अतः प्रश्न का उत्तर नहीं है।"),
    ("hi", "इसलिए, उत्तर नहीं देने योग्य है।"),
    ("hi", "इसलिए, उत्तर निर्धारित नहीं किया जा सकता।"),
    (
        "hi",
        "लेकिन विशेष रूप से भुवनेश्वर में बने लघु उद्योग से संबंधित विशिष्ट जानकारी दिए गए अनुच्छेदों में नहीं मौजूद है।",
    ),
    # mr: conclusions, bare "answer: none", "not in the passages", "not clear"
    ("mr", "त्यामुळे उत्तर नाही."),
    ("mr", "त्यामुळे उत्तर देता येत नाही."),
    ("mr", "त्यामुळे प्रश्नाचे उत्तर मिळत नाही."),
    ("mr", "त्यामुळे प्रश्नाचे उत्तर दिलेल्या उताऱ्यांमध्ये नाही."),
    ("mr", "उत्तर नाही"),
    ("mr", "उताऱ्यांमध्ये या प्रश्नाचे उत्तर नाही."),
    ("mr", "उतार्यांमध्ये या प्रश्नाचे उत्तर नाही."),
    ("mr", "दिलेल्या उताऱ्यांमध्ये शहजहान हा कुणाचा नातू होता हे स्पष्ट नाही."),
    ("mr", "त्यांचे निधन झाले असल्याचे उताऱ्यांमध्ये सांगितले नाही."),
    # bn: "not in the given passages" where the last word before the negation is the item
    ("bn", "প্রদত্ত অনুচ্ছেদগুলিতে আলাউদ্দিনের শাসনকাল নেই।"),
    ("bn", "প্রদত্ত অনুচ্ছেদগুলিতে সর্বভারতীয় কিষানসভার প্রথম সভাপতির নাম নেই।"),
    ("bn", "অমর্ত্য সেনের যাদবপুর বিশ্ববিদ্যালয়ে শিক্ষকতা করার সময় অনুচ্ছেদে কোনো তথ্য দেওয়া নেই।"),
    # kn: "not in the paragraphs", "no information"
    ("kn", "ನೀಡಿರುವ ಪ್ಯಾರಾಗಳಲ್ಲಿ ಗೋಪಾಲ ಕೃಷ್ಣ ಗೋಖಲೆಯವರ ಮರಣ ಹೊಂದಿದ ವರ್ಷ ಇಲ್ಲ."),
    ("kn", "ಪ್ರಾಚೀನ ಚೋಳರು ಮತ್ತು ವಿಜಯಾಲಯ ಸಾಮ್ರಾಜ್ಯಗಳ ನಡುವಿನ ಕಾಲಗಳ ಬಗ್ಗೆ ಸಾಕಷ್ಟು ವಸ್ತುನಿಷ್ಠ ಮಾಹಿತಿ ಇಲ್ಲ."),
]
# Marathi refusal examples suggested with AI assistance and verified by a native speaker.
NATIVE_HEDGES = [
    ("mr", "दिलेल्या उताऱ्यांमध्ये याबद्दल कोणतीही माहिती नाही."),
    ("mr", "या प्रश्नाच्या उत्तराचा उताऱ्यांमध्ये उल्लेख नाही."),
    ("mr", "याबद्दल उताऱ्यांमध्ये काहीही सांगितलेले नाही."),
    # missed by the D-063 patterns, matched since D-067
    ("mr", "दिलेल्या माहितीवरून या प्रश्नाचे उत्तर सांगता येत नाही."),
    ("mr", "उताऱ्यांमध्ये यासंबंधी पुरेशी माहिती दिलेली नाही."),
    ("mr", "या प्रश्नाचे उत्तर दिलेल्या उताऱ्यांमध्ये सापडत नाही."),
    ("mr", "दिलेल्या उताऱ्यांवरून निश्चित उत्तर देता येत नाही."),
    ("mr", "दिलेल्या मजकुरात या प्रश्नाचे उत्तर उपलब्ध नाही."),
]

# Sentences that talk about the passages or about something missing but still say something.
STILL_CLAIMS = [
    # a factual half before "but ... not mentioned": dropping the sentence would hide the claim
    (
        "hi",
        "अनुच्छेद में बताया गया है कि हर्षवर्धन ने सती प्रथा पर प्रतिबंध लगाया था, "
        "लेकिन किस विशेष व्यक्ति को बचाया गया है, इसका उल्लेख नहीं है।",
    ),
    (
        "hi",
        "पाँचवीं शताब्दी ई. पू. के अन्त से छठी शताब्दी ई. तक उत्तर प्रदेश अपनी वर्तमान सीमा से बाहर "
        "केन्द्रित शक्तियों के नियंत्रण में रहा, लेकिन उत्तरापथ का युद्ध के बारे में कोई विवरण "
        "दिए गए अनुच्छेदों में नहीं है।",
    ),
    ("hi", "दिल्ली के तापमान की जानकारी दी गई है, लेकिन दादरा और नगर हवेली के तापमान नहीं।"),
    # a negative statement about the world, not a statement about what the passages contain
    ("hi", "दिए गए अनुच्छेदों में अम्बेडकर किसी विशेष अनुच्छेद के खिलाफ नहीं थे।"),
    # no reference to the passages: a constitution's article, a plain absence
    ("hi", "दादरा और नगर हवेली में सर्दी के दिनों में तापमान का उल्लेख नहीं किया गया है।"),
    ("mr", "ताजमहालच्या उंचीचा उल्लेख आहे, परंतु त्याची उंची निश्चित असलेली नाही."),
    ("mr", "दिल्लीचा सर्वात प्राचीन उल्लेख महाभारत नावाच्या महापुराणात आढळतो."),
    ("bn", "অশোকের নাম তাঁর ত্রয়োদশ শিলালিপিতে উল্লেখিত রয়েছে।"),
    ("bn", "পশ্চিমবঙ্গের উল্লেখ আছে, যেখানে আলু উৎপাদনে দ্বিতীয় স্থান অধিকার করেছে।"),
    (
        "kn",
        "ಇಲ್ಲಿ ನರ್ಮದಾ ನದಿ ಹರಿಯುವ ದೂರ 150 ಕಿಮೀ ಮತ್ತು ತಾಪಿ ನದಿ ಹರಿಯುವ ದೂರ 6,600 ಮೀ (21,70೦ ಫೆಟ್) ಎಂಬ ಮಾಹಿತಿ ನೀಡುತ್ತದೆ.",
    ),
]

CONSTRUCTED = [
    # a constitution's articles are not the passages shown
    ("hi", "संविधान के अनुच्छेदों में इसका उल्लेख नहीं है।"),
    ("hi", "भारतीय संविधान के किसी अनुच्छेद में इसका उल्लेख नहीं है।"),
    # a factual clause after the refusal
    ("hi", "अतः उत्तर नहीं दिया जा सकता, लेकिन दिल्ली भारत की राजधानी है।"),
    ("mr", "उत्तर नाही, पण दिल्ली ही भारताची राजधानी आहे."),
    ("mr", "त्यामुळे उत्तर नाही, पण दिल्ली ही भारताची राजधानी आहे."),
    ("mr", "उत्तर नाहीच, पण शहराचे नाव पुणे आहे."),
    ("kn", "ದೆಹಲಿ ಭಾರತದ ರಾಜಧಾನಿ, ಆದರೆ ಈ ಪ್ರಶ್ನೆಯ ಬಗ್ಗೆ ಮಾಹಿತಿ ಇಲ್ಲ."),
    # "उत्तर" is also "north"
    ("hi", "अतः उत्तर प्रदेश में यह योजना नहीं है।"),
    ("mr", "त्यामुळे उत्तर भारतात पाऊस नाही."),
    # a negative about the world, not about what the passages contain
    ("hi", "दिए गए अनुच्छेदों में मुंबई भारत की राजधानी नहीं है।"),
    ("hi", "दिए गए अनुच्छेदों में गांधी को नोबेल पुरस्कार नहीं दिया गया।"),
    ("hi", "अतः उसने उत्तर नहीं दिया।"),
    ("mr", "दिलेल्या उताऱ्यांमध्ये मुंबई ही भारताची राजधानी नाही."),
    ("mr", "दिलेल्या उताऱ्यांमध्ये गांधींना नोबेल पारितोषिक दिलेले नाही."),
    # D-067: near-misses of the patterns made from the native speaker's sentences
    ("mr", "उताऱ्यांमध्ये शेतकऱ्यांना योजनेबद्दल माहिती दिलेली नाही."),
    ("mr", "उताऱ्यांमध्ये दिल्ली ही राजधानी आहे, याबद्दल माहिती दिलेली नाही."),
    ("mr", "उताऱ्यांमध्ये दिल्ली ही राजधानी आहे,याबद्दल माहिती दिलेली नाही."),  # no space
    ("mr", "उताऱ्यांमध्ये दिल्ली ही राजधानी आहे;याबद्दल माहिती दिलेली नाही."),
    ("mr", "दिल्ली ही राजधानी आहे, या प्रश्नाचे उत्तर उताऱ्यांमध्ये सापडत नाही."),
    ("mr", "दिलेल्या उताऱ्यांवरून निश्चित उत्तर देता येत नाही, पण शहराचे नाव पुणे आहे."),
    ("mr", "दिलेल्या माहितीवरून उत्तर भारतात पाऊस पडत नाही."),
    # someone who did not give, get or say something (review of #141)
    ("mr", "उताऱ्यांमध्ये शेतकऱ्यांनाही योजनेबद्दल माहिती दिलेली नाही."),
    ("mr", "उताऱ्यांमध्ये शेतकऱ्यांनी योजनेबद्दल माहिती दिलेली नाही."),
    ("mr", "उताऱ्यांमध्ये सरकारने योजनेबद्दल माहिती दिलेली नाही."),
    ("mr", "उताऱ्यांमध्ये शेतकऱ्यांसाठी योजनेबद्दल माहिती दिलेली नाही."),
    ("mr", "उताऱ्यांमध्ये मंत्र्यांनी उत्तर दिलेले नाही."),
    ("mr", "उताऱ्यांमध्ये महाराष्ट्राला मंत्रिमंडळात स्थान दिलेले नाही."),
    ("mr", "उताऱ्यांमध्ये सरकारने कारण दिलेले नाही."),
    ("mr", "उताऱ्यांमध्ये विद्यार्थ्यांना वर्ष दिलेले नाही."),
    ("mr", "दिलेल्या उताऱ्यांमध्ये राजाने प्रधानाला सांगितले नाही."),
    ("mr", "दिलेल्या उताऱ्यांमध्ये राजाला कोणताही मुलगा नाही."),
    ("mr", "या प्रश्नाचे निश्चित उत्तर नाही."),  # may be about the question, not the passages
    ("mr", "सरकारने माहिती दिलेली नाही."),
]


@pytest.mark.parametrize(("lang", "sentence"), HEDGES + NATIVE_HEDGES)
def test_a_real_hedge_is_a_refusal_sentence(lang, sentence):
    assert is_refusal_sentence(sentence, lang)


@pytest.mark.parametrize(("lang", "sentence"), STILL_CLAIMS + CONSTRUCTED)
def test_a_sentence_that_still_says_something_is_not_a_refusal(lang, sentence):
    assert not is_refusal_sentence(sentence, lang)


@pytest.mark.parametrize(
    "sentence",
    [
        "दिलेल्या उताऱ्यांमध्ये त्यांचे जन्मस्थान दिलेले नाही.",
        "उताऱ्यांमध्ये ताजमहालाच्या उंचीबद्दल माहिती दिलेली नाही.",
        "उतार्\u200dयांमध्ये याबद्दल माहिती उपलब्ध नाही.",  # र् + joiner, as Llama-3.1-8B writes it
        "त्यामुळे, उत्तर दिलेल्या उताऱ्यांमध्ये नाही",
    ],
)
def test_marathi_variants_of_the_native_forms(sentence):
    assert is_refusal_sentence(sentence, "mr")


@pytest.mark.parametrize("end", ["", ".", "।", " ।"])
def test_the_bare_marathi_refusal_matches_with_any_sentence_end(end):
    assert is_refusal_sentence("उत्तर नाही" + end, "mr")


def test_only_the_refusal_sentence_of_a_partial_answer_is_dropped():
    # hi-q000147 (Qwen3-4B, val): an absence statement that does not name the passages stays a
    # claim; the one that does is dropped
    answer = (
        "दादरा और नगर हवेली में सर्दी के दिनों में तापमान का उल्लेख नहीं किया गया है। "
        "अनुच्छेद में इसके बारे में कोई जानकारी नहीं है।"
    )
    dropped = [s.text for s in refusal_sentences(answer, "hi")]
    assert dropped == ["अनुच्छेद में इसके बारे में कोई जानकारी नहीं है।"]
