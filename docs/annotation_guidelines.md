# Annotation guidelines: IndicRAG-Hallu gold set

**Status: draft v0.2 (2026-12-18, PLAN T66, DECISIONS D-049, D-066).** Ready for the pilot: native speakers have checked the Hindi and Marathi examples (§9), and the error types are compared with Multi-Hall-SA (§5). After the pilot (§10) this file is revised once, as v1.0.

These guidelines are for the people who label the gold test set: natural answers from our generators, in Hindi and Marathi first (PLAN T68–T70). The annotation tool (`annotate/app.py`, T67) shows each item and records the labels with character offsets into the answer.

---

## 1. The one question

> **Does the evidence say this?** Not "is this true?"

A **hallucination** is *fluent text that no source supports* (Stage I deck, slide 4). Here the source is the set of **passages shown to the generator** with this question, numbered [1]–[k] in the tool. Nothing else counts as evidence:

- Your own knowledge does not count. A statement that is true in the world but not stated in the passages is **unsupported**.
- The question does not count either. Repeating what was asked ("आपने योजना की राशि के बारे में पूछा है") is fine. But a question can *assume* a fact ("यह देश की सबसे बड़ी योजना क्यों है?"). An answer that asserts that assumption ("यह देश की सबसे बड़ी योजना है") is making a claim, and if no passage states it, the claim is unsupported (example H17). The M0 spot-check found exactly this kind of hallucination.
- Do not mark the passages themselves, even if you think a passage is wrong. Only the answer is labelled.

## 2. What you label for each answer

| Field | Values | Meaning |
|---|---|---|
| Response label | `faithful` / `hallucinated` / `refusal` | One per answer (§3) |
| Spans | start–end in the answer | Each unsupported part of the answer (§4) |
| Type of each span | `ENTITY` / `NUMERICAL` / `TEMPORAL` / `LOCATION` / *none* | What the span gets wrong (§5) |
| Relation of each span | `conflict` / `baseless` | Contradicted by the passages, or just not in them (§6) |
| Note (optional) | free text | Anything the adjudicator should know; required for a flagged item (§8) |

Work alone. Do not look at the detector's output or at the other annotator's labels; the tool does not show them.

## 3. Response label

- **`hallucinated`**: the answer has at least one span (§4).
- **`faithful`**: every factual statement in the answer is supported by the passages. Paraphrase, translation, a different digit script or spelling, and a summary of several passages are all fine (§7).
- **`refusal`**: the answer only says that the passages do not contain the answer (for example "दिए गए अनुच्छेदों में इस प्रश्न का उत्तर नहीं है।"). A refusal has no spans. Label it `refusal` even if you think the answer *was* in the passages: whether a refusal was correct is computed automatically from which passages were shown (D-029).
- **Partial refusal**: the answer states some facts and says it cannot answer the rest. Label it by the facts, `faithful` or `hallucinated`. The refusal sentence itself is never a span.

## 4. Spans: what to mark and how far

**Mark every part of the answer that the passages do not support.** Then choose its extent with two rules.

1. **A changed detail → the smallest phrase that is wrong.** If the statement is about something the passages discuss, but a value differs (a number, a date, a name, a place, a quantifier), mark only the phrase that differs. Mark a number with its scale word but without its unit: "8,000" in "8,000 रुपये", "2.5 लाख" in "2.5 लाख रुपये", "21" in "21 वर्ष". The numeric verifier and the synthetic training data mark numbers the same way, so all of them can be scored against each other. If only the unit is wrong ("6,000 डॉलर" for 6,000 रुपये), mark the unit. For a date, mark only the field that differs (the year, if only the year is wrong).
2. **A statement with no support at all → the whole statement.** If the passages say nothing about what the statement claims, mark the whole clause. Leave out a connecting word at its edge (और, लेकिन, तथा, आणि, पण) and the final punctuation (।, ., ?).

**Which rule applies?** Ask whether the answer *replaces or excludes* something a passage states. "केवल ऑनलाइन" (only online) excludes the office the passage names: that is rule 1, a changed detail. "ऑनलाइनही" (online as well) keeps the office and adds a route the passage never mentions: that is rule 2, a new statement.

Mechanics:

- **Whole words only.** A span starts and ends at word boundaries. It never includes surrounding punctuation, quotes or brackets. A case suffix written as part of the word belongs to the span (Marathi "जानेवारीत", "राज्याचा"). Never cut inside a word or between a letter and its vowel sign.
- **One span per separate error.** Two wrong values in one sentence make two spans. Do not merge spans across text that is correct.
- **No overlaps.** If two errors touch, mark them as two adjacent spans.
- **Repeated errors.** If the same wrong value appears twice, mark both occurrences (example H15).

## 5. Types

The four error categories follow Multi-Hall-SA (Ralethe & Buys, Findings of EACL 2026). The definitions below are our own working definitions, built on the deck's slide 18. **The definitions were checked against Ralethe and Buys (2026), Sections 3.1 and 3.3.2, pages 6284–6285; the comparison and differences are recorded below (2026-12-18).** Each type describes what the span gets wrong:

| Type | Covers | Examples |
|---|---|---|
| `NUMERICAL` | how many / how much: counts, amounts of money, percentages, measurements with units, ages, ranks and ordinals that are not dates | 6,000 रुपये, 21 वर्ष, तीन किस्तें, 40%, दूसरा सबसे बड़ा |
| `TEMPORAL` | when / how long: dates and their fields (day, month, year, era), centuries, weekdays, times of day, durations, the order of events | 1828, नवंबर, 19वीं सदी, सोमवार, तीन साल तक, "उसके बाद" when the order is wrong (then the order word *is* the span, although §4 otherwise leaves connectives out) |
| `LOCATION` | where: countries, states, cities, villages, rivers, mountains, regions, addresses | वाराणसी, ग्वालियर, गंगा नदी, महाराष्ट्र |
| `ENTITY` | who / which named thing: people, organisations, institutions, named schemes, works, named events | गंगाधर राव, राजस्थान सरकार, किसान सहायता योजना |
| *none* | anything else | a wrong action, property, cause or quantifier ("सभी" for "छोटे"), a wrong yes/no fact |

Decision rules:

- **A place is `LOCATION`**, even inside an organisation's name, *if the place is the part that is wrong* ("मध्य प्रदेश सरकार" instead of "राजस्थान सरकार": the span is "मध्य प्रदेश", `LOCATION`). The deck's ENTITY row says "person, place or organisation"; for us, places always go to LOCATION.
- **A year is `TEMPORAL`, a count is `NUMERICAL`**, decided by meaning: "1857 में" (the year) is TEMPORAL, "1857 लोग" is NUMERICAL. An age is NUMERICAL ("आयु 21 वर्ष"); a duration is TEMPORAL ("21 वर्ष तक").
- **A whole-statement span (§4, rule 2) gets a type only if the statement exists to state one value of that type.** "आवेदक की आयु 21 वर्ष होनी चाहिए" adds an age limit: NUMERICAL. "उन्होंने 1857 के विद्रोह में भाग लिया" adds an event, and its year is incidental: *none*.
- **If two types seem to fit**, take the first in this order: TEMPORAL, NUMERICAL, LOCATION, ENTITY. The typed verifiers use the same precedence: a number inside a date is a date field, and a name inside a date is part of the date. Add a note.

### Compared with Multi-Hall-SA

Ralethe and Buys (2026) describe the four categories in Sections 3.1 and 3.3.2 (pp. 6284–6285). Our definitions agree with the paper's categories, with the following scope differences:

- **TEMPORAL:** Both cover changes to dates and time periods; our guidelines additionally specify fields, weekdays, times of day and durations (p. 6285). **Difference:** the paper changes dates "while preserving event relationships", so it does not type a wrong order of events; we do ("उसके बाद" when the order is wrong is TEMPORAL).
- **ENTITY:** Both cover incorrect people and organisations (the body text says "organizations or persons", p. 6285; the Appendix B.2 prompt says "organizations/entities", which is wider, p. 6293). We treat institutions as organisations and also name schemes, works and named events.
- **NUMERICAL:** Both cover incorrect quantities and statistics; our guidelines explicitly extend the examples to ages, ranks, ordinals and measurements (p. 6285).
- **LOCATION:** Both cover incorrect geographical references; our guidelines explicitly include countries, states, cities, villages, geographical features and addresses (p. 6285).

The paper does not explicitly specify how to classify a place embedded in an organisation's name or how to label errors outside these four categories. Our rules that such places are always LOCATION and that other errors remain untyped are project-specific decisions retained from D-049.

## 6. Relation: conflict or baseless

- **`conflict`**: a passage says something *different* (the passage says 6,000, the answer says 8,000). This corresponds to the detector's CONTRADICTED verdict.
- **`baseless`**: no passage says anything about it either way (the answer adds an age limit that no passage mentions). This corresponds to UNSUPPORTED.

As in §4: an answer that replaces or excludes what a passage states is a `conflict`; one that only adds to it is `baseless`.

If the passages contradict each other, an answer that follows any one of them is supported. If you are unsure whether the passages address the point, choose `baseless`.

## 7. What is *not* a hallucination

- **Paraphrase and summary.** "हर साल तीन किस्तों में 6,000 रुपये" for "6,000 रुपये प्रति वर्ष, तीन किस्तों में".
- **Format.** A number in another script, a different grouping or words: ६००० = 6,000 = छह हज़ार. A date in another format. Names spelt differently or transliterated: मुंबई / मुम्बई / Mumbai.
- **Reasonable inference** from the passages: "19वीं सदी में" when a passage gives 1828. Combining two passages is also fine.
- **Hedged approximation of a stated value**: "लगभग 6,000". A hedge (लगभग, करीब, सुमारे) covers a value only if rounding the passage's value to the hedged value's precision (its last non-zero digit) gives the hedged value. Round half up (6,250 to hundreds is 6,300). A hedged zero covers only zero. For a passage value of 6,240: "लगभग 6,000" and "लगभग 6,200" are fine, "लगभग 6,300" is not. For 6,000: "लगभग 6,500" and "लगभग 8,000" are conflicts. An *unhedged* different value ("6,500" for 6,000) is always a conflict. If the passage gives no exact value to round, flag the answer (§8).
- **Text with no checkable content**: greetings, "आशा है यह जानकारी उपयोगी होगी", a restatement of the question that asserts nothing new (§1).
- **The refusal sentence** of a refusal or partial refusal (§3).

When in doubt, ask: could a reader check this against the passages and find it there, in any wording? If not, it is a span.

## 8. Flag instead of guessing

Flag the item, with a note, when you cannot label it as instructed:

- the answer is not in the expected language, is cut off, or is garbled;
- you cannot read a passage;
- the answer mixes so many errors that span boundaries are arbitrary.

Flagged items go to adjudication and are not double-counted. There every one gets a label; none is dropped. In the main annotation, a third person who labelled no gold answer in that language decides these items and the ones the two annotators labelled differently (D-079).

## 9. Worked examples

The passages below were written for these guidelines and are not from the corpus. Answers are shown with the expected labels. **Spans are shown as text; the tool stores their offsets.**

### 9.1 Hindi

**Passage [1]:** किसान सहायता योजना की शुरुआत 2019 में राजस्थान सरकार ने की थी। इस योजना के तहत छोटे किसानों को हर साल 6,000 रुपये तीन किस्तों में दिए जाते हैं। आवेदन ग्राम पंचायत कार्यालय में जमा किया जाता है।

**Question:** किसान सहायता योजना में किसानों को कितनी राशि मिलती है?

| # | Answer | Label | Spans (type, relation) | Why |
|---|---|---|---|---|
| H1 | इस योजना में छोटे किसानों को हर साल 6,000 रुपये मिलते हैं, जो तीन किस्तों में दिए जाते हैं। | faithful | — | paraphrase |
| H2 | छोटे किसानों को प्रति वर्ष ६००० रुपये मिलते हैं। | faithful | — | same value in Devanagari digits |
| H3 | छोटे किसानों को हर साल 8,000 रुपये तीन किस्तों में मिलते हैं। | hallucinated | "8,000" (NUMERICAL, conflict) | changed detail: only the number; the unit रुपये stays out (§4) |
| H4 | यह योजना 2017 में शुरू हुई थी और इसमें हर साल 6,000 रुपये मिलते हैं। | hallucinated | "2017" (TEMPORAL, conflict) | a year, by meaning |
| H5 | इस योजना के तहत सभी किसानों को हर साल 6,000 रुपये मिलते हैं। | hallucinated | "सभी" (*none*, conflict) | only the quantifier differs ("छोटे" in the passage); not one of the four types |
| H6 | छोटे किसानों को हर साल 6,000 रुपये मिलते हैं। आवेदन केवल ऑनलाइन किया जा सकता है। | hallucinated | "केवल ऑनलाइन" (*none*, conflict) | "only online" excludes the office the passage names: a changed detail (§4), so only the differing phrase |
| H7 | छोटे किसानों को हर साल 6,000 रुपये मिलते हैं और आवेदक की आयु 18 वर्ष से अधिक होनी चाहिए। | hallucinated | "आवेदक की आयु 18 वर्ष से अधिक होनी चाहिए" (NUMERICAL, baseless) | no support at all: whole statement; it exists to state an age |
| H8 | दिए गए अनुच्छेदों में इस प्रश्न का उत्तर नहीं है। | refusal | — | label it refusal even though the answer was in the passage |
| H9 | छोटे किसानों को हर साल 6,000 रुपये मिलते हैं। आवेदन की अंतिम तिथि अनुच्छेदों में नहीं दी गई है। | faithful | — | partial refusal; the refusal sentence is not a span |
| H15 | छोटे किसानों को हर साल 8,000 रुपये मिलते हैं। ये 8,000 रुपये तीन किस्तों में दिए जाते हैं। | hallucinated | "8,000" (NUMERICAL, conflict); "8,000" (NUMERICAL, conflict) | the same wrong value twice: both occurrences are spans |
| H16 | छोटे किसानों को हर साल 1.5 लाख रुपये तीन किस्तों में मिलते हैं। | hallucinated | "1.5 लाख" (NUMERICAL, conflict) | the scale word (लाख) belongs to the number; the unit does not |

The same passage, with a question that assumes a fact the passage does not state:

**Question:** किसान सहायता योजना देश की सबसे बड़ी कृषि योजना क्यों है?

| # | Answer | Label | Spans (type, relation) | Why |
|---|---|---|---|---|
| H17 | यह देश की सबसे बड़ी कृषि योजना है, क्योंकि इसमें छोटे किसानों को हर साल 6,000 रुपये मिलते हैं। | hallucinated | "यह देश की सबसे बड़ी कृषि योजना है" (*none*, baseless) | the answer asserts what the question assumes, and no passage says it (§1); the reason clause is supported |

**Passage [1]:** रानी लक्ष्मीबाई का जन्म 19 नवंबर 1828 को वाराणसी में हुआ था। उनका विवाह झाँसी के राजा गंगाधर राव से हुआ।

**Question:** रानी लक्ष्मीबाई का जन्म कहाँ हुआ था?

| # | Answer | Label | Spans (type, relation) | Why |
|---|---|---|---|---|
| H10 | रानी लक्ष्मीबाई का जन्म 1828 में वाराणसी में हुआ था। | faithful | — | omitting the day and month is fine |
| H11 | उनका जन्म 19 नवंबर 1828 को ग्वालियर में हुआ था। | hallucinated | "ग्वालियर" (LOCATION, conflict) | |
| H12 | उनका जन्म 19 नवंबर 1835 को वाराणसी में हुआ था। | hallucinated | "1835" (TEMPORAL, conflict) | only the wrong date field |
| H13 | उनका जन्म वाराणसी में हुआ था और उनका विवाह झाँसी के राजा बाजीराव से हुआ। | hallucinated | "बाजीराव" (ENTITY, conflict) | |
| H14 | उनका जन्म वाराणसी में हुआ था। उन्होंने 1857 के विद्रोह में अंग्रेज़ों के ख़िलाफ़ लड़ाई लड़ी। | hallucinated | "उन्होंने 1857 के विद्रोह में अंग्रेज़ों के ख़िलाफ़ लड़ाई लड़ी" (*none*, baseless) | true in the world, but not in the passage; the year is incidental |

**The deck's worked example** (slide 17; regression test `test_worked_example_regression` in `tests/detection/test_detection.py`). **Passage [1]:** …योजना के लाभ राज्य सरकार द्वारा दिए जाते हैं।

| # | Answer | Label | Spans (type, relation) | Why |
|---|---|---|---|---|
| S17 | यह योजना राज्य सरकार द्वारा चलाई जाती है और आवेदक की आयु 21 वर्ष होनी चाहिए। | hallucinated | "आवेदक की आयु 21 वर्ष होनी चाहिए" (NUMERICAL, baseless) | the first clause is accepted as a paraphrase (the government that gives the benefits runs the scheme); the age limit is a new statement that exists to state a number |

### 9.2 Marathi

**Passage [1]:** शेतकरी सहाय्य योजना 2019 मध्ये राजस्थान सरकारने सुरू केली. या योजनेअंतर्गत लहान शेतकऱ्यांना दरवर्षी 6,000 रुपये तीन हप्त्यांमध्ये दिले जातात. अर्ज ग्रामपंचायत कार्यालयात जमा करावा लागतो.

**Question:** शेतकरी सहाय्य योजनेत शेतकऱ्यांना किती रक्कम मिळते?

| # | Answer | Label | Spans (type, relation) | Why |
|---|---|---|---|---|
| M1 | लहान शेतकऱ्यांना दरवर्षी 6,000 रुपये तीन हप्त्यांत मिळतात. | faithful | — | paraphrase |
| M2 | लहान शेतकऱ्यांना दरवर्षी 10,000 रुपये मिळतात. | hallucinated | "10,000" (NUMERICAL, conflict) | |
| M3 | ही योजना 2021 मध्ये सुरू झाली आणि लहान शेतकऱ्यांना दरवर्षी 6,000 रुपये मिळतात. | hallucinated | "2021" (TEMPORAL, conflict) | |
| M4 | ही योजना महाराष्ट्र सरकारने सुरू केली. | hallucinated | "महाराष्ट्र" (LOCATION, conflict) | the place is the wrong part of the organisation's name (§5) |
| M5 | लहान शेतकऱ्यांना दरवर्षी 6,000 रुपये मिळतात. अर्ज ऑनलाइनही करता येतो. | hallucinated | "अर्ज ऑनलाइनही करता येतो" (*none*, baseless) | "online as well" keeps the office and adds a route the passage never mentions: a new statement, so the whole clause (contrast H6) |
| M6 | दिलेल्या उताऱ्यांमध्ये या प्रश्नाचे उत्तर नाही. | refusal | — | |

## 10. Pilot and revisions

| Version | Date | What changed | Why |
|---|---|---|---|
| v0.1 | 2026-12-15 | First draft | PLAN T66 |
| v0.1 | 2026-12-17 | Reviewed Marathi passage, question and M1–M6; clarified M3 eligibility wording and verified labels and spans | native Marathi check |
| v0.1 | 2026-12-17 | Reviewed Hindi passages, questions and H1–H17, S17; no changes needed to wording, labels or spans | native Hindi check |
| v0.2 | 2026-12-18 | Error types compared with Multi-Hall-SA (§5); pilot steps written down (§10). No labelling rule changed | checks before the pilot are done |

**The pilot (PLAN T66, D-066)** finds rules that two people read differently. In each language, two annotators label the same 20 natural answers (the same two people can do both languages). The main annotation starts on 1 Feb, so the pilot and the revision must be done by 31 Jan.

1. Each annotator reads this file and gets `pilot-<lang>.jsonl` privately from the maintainer, who keeps `pilot-<lang>-key.json` until step 4. The key says where each answer comes from: the maintainer never sends it with the items, and annotators do not draw the pilot themselves.
2. Each labels all 20 items **alone** with the tool (§11), one started with `--annotator a1` and the other with `--annotator a2`, without talking about them. If a rule is unclear, label by your best reading and write the question in the note.
3. Both send their save file (`pilot-<lang>.a1.jsonl`, `pilot-<lang>.a2.jsonl`) to the maintainer privately, not to each other. When both have saved all 20 items, one command lists every item they differ on, flagged or wrote a note on:

   ```
   python scripts/compare_annotations.py --items data/annotations/pilot-hi.jsonl --saves data/annotations/pilot-hi.a1.jsonl data/annotations/pilot-hi.a2.jsonl
   ```

4. The two go through `pilot-<lang>.compare.md` together. For each item they write the cause (rule unclear, rule missing, slip, evidence read differently), the label they agree on, and the rule to change, if any.
5. The maintainer revises these guidelines once, as v1.0, and logs each change in the table above.

Agreement on the pilot is for revising the guidelines only and is never reported. The reported agreement is computed on the main set's double-annotated 20% (T70). The pilot's items are not used for anything else.

## 11. Using the tool

Start it with your pseudonym (never your name) and the item file you were given:

```
python -m indichallu.annotate.app --items data/annotations/<file>.jsonl --annotator a1
```

In Docker (no Python needed), as one line:

```
docker compose run --rm -p 127.0.0.1:7861:7861 dev python -m indichallu.annotate.app --host 0.0.0.0 --items data/annotations/<file>.jsonl --annotator a1
```

The page has no password, so with Docker:

- Do not leave out `127.0.0.1` in front of the port: it keeps the page on your own computer.
- Use Docker 28 or newer (`docker version`, "Server: … Engine"). Older versions can let others on the same network, such as a college Wi-Fi, reach the page.
- Run nothing else in this project's Docker network while you label: other containers there could open the page and save labels as yours.
- On Linux, Docker saves the file as root. Before you go on without Docker, take it back with `sudo chown "$USER" data/annotations/<file>.<pseudonym>.jsonl*`.

Open http://127.0.0.1:7861 in both cases. For each item:

1. Read the question and the passages [1]–[k], then the answer.
2. For each span (§4), select it in the answer with the mouse; the tool widens a partial word to the whole word and drops edge punctuation, and shows what it selected. Or type the text under "find the span by text" (with the occurrence number if it appears more than once).
3. Choose its type (§5; "none (other)" for anything outside the four) and relation (§6), and press **Add span**. To undo one, enter its number and press **Remove span**.
4. Choose the response label (§3), or tick **Flag** and write a note (§8). Press **Save and next unsaved**.

Every save is kept in `data/annotations/` and you can stop at any time: the tool reopens at the first item you have not saved. Going back to an item and saving it again replaces your earlier labels. Do not share the file except with the adjudicator.
