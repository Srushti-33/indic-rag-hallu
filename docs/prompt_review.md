# Prompt template review (PLAN T52, DECISIONS D-041)

For native speakers reviewing a prompt template. It takes about 10 minutes.

## What the prompt is for

A language model receives this prompt, then up to three numbered passages from Wikipedia and a question. It must answer **only from the passages**, in your language, in one or two sentences. If the passages do not contain the answer, it must write one fixed sentence instead. Later, our system checks every answer against the passages, so the instructions must be clear and natural to a native reader.

## The template, in English

Every language has the same content (the Hindi version, `hi.txt`, is approved):

```
Read the passages given below and answer the question.

Rules:
- Use only the information given in these passages. Do not add any information of your own.
- Give the answer in <language>, in one or two sentences.
- If the answer is not in the passages, write only this: "The given passages do not contain the answer to this question."

Passages:
{passages}

Question: {question}
Answer:
```

`{passages}` and `{question}` are filled in by the program. Do not translate or change them.

## Files

| Language | File | Reviewer |
|---|---|---|
| Marathi | `src/indichallu/generation/prompts/mr.txt` | team |
| Gujarati | `src/indichallu/generation/prompts/gu.txt` | native-speaker contact |
| Punjabi | `src/indichallu/generation/prompts/pa.txt` | native-speaker contact |
| Tamil | `src/indichallu/generation/prompts/ta.txt` | native-speaker contact |
| Telugu | `src/indichallu/generation/prompts/te.txt` | native-speaker contact |

Bengali, Kannada and Malayalam have no reviewer. They are used as written and reported as unreviewed (D-037).

## Please check

1. **Meaning.** Does each line say the same as the English above, with nothing added or lost?
2. **Natural.** Would a native reader find it clear and polite? Is it formal register, as for an exam or an official form?
3. **Words.** Is the word chosen for "passage" a natural one for a short piece of text? (Hindi uses अनुच्छेद.)
4. **The refusal sentence** (in quotes). Is it the most natural way to say "the given passages do not contain the answer to this question"? A model will copy it word for word.
5. **Spelling.** Any typing or spelling mistakes?

## How to send changes

Send the corrected text, or a list of changes. The maintainer then updates the file and changes the language's entry in `configs/generation/prompt_review.yaml` to `status: approved`, with the date. If the refusal sentence changes, its pattern in `configs/refusals.yaml` is updated, and the tests check that the two still match.

## Also check: the words that split an answer into claims (T53, D-044)

Our system cuts each answer into short claims and checks each claim on its own. It cuts at "and"/"but" words only when both sides are full clauses. Your language's block in `configs/detection/decompose.yaml` lists:

- `conjunctions`: the words it cuts at, with their meaning in the comment above them;
- `leading_demonstratives`: "this/that" words it removes from the start of a claim ("this scheme is run by…" → "scheme is run by…").

Please check (about 5 minutes):

1. Does each listed word almost always join two clauses, as "and" or "but"? A word that often means something else (like "also", "if" or "when") should come out.
2. Is a common "and"/"but" word of formal written language missing?
3. Are the "this/that" words right, and are any common ones missing?

Send changes the same way as for the prompt. The maintainer updates the file and sets the language's `review` to `approved` with the date.
