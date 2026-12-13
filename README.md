# Viva

**Your notes, turned into a tutor that checks what you actually understood.**

Live app: **https://viva-tutor.streamlit.app/**

Demo video (62 seconds): **https://cdn.jsdelivr.net/gh/Harshit-shrivastav/viva-tutor@main/static/viva-demo.mp4**

Viva takes a PDF, a page of pasted notes or a web page, finds the topics inside it, and quizzes the learner on those topics only. Answers are marked against the exact passage they came from, with a score, what was right, what was missing, and the page to re-read. Every answer updates a weak-topics view, and "practise my weak topics" brings the weakest topics back first.

![Practice view](docs/practice.png)

*A question from the material, the learner's answer, the score, what was covered and missed, and the passage with its page.*

![Weak topics](docs/weak-topics.png)

*Weakness per topic after a few answers, with when each topic is due to come back.*

## What the learner sees

1. **Topics**: the document's own headings, or topics clustered from the text when a PDF has no structure.
2. **Questions that need an explanation**: reason-giving ("what reason does the material give for this"), explain-in-your-own-words, what-would-happen-if, definitions, and spot-the-mistake statements built by swapping a term for one from another topic.
3. **Marking**: a score out of 100, the key points you covered, the ones you missed, and the quoted passage with its page number.
4. **Weak topics**: a bar chart of weakness per topic, updating after every answer, plus a one-click practice mode for the weakest three.
5. **Ask your material**: a free question either answered from the material with the passage shown, or refused honestly when the material does not cover it.
6. **Language**: questions and feedback in English or Hindi.

## How the AI works

Two layers, and the second one is optional by design.

**Local embeddings (always on).** A quantised `all-MiniLM-L6-v2` sentence encoder runs on CPU through ONNX Runtime, from `models/minilm-int8.onnx` inside this repo. No download at runtime, no API, no key. It is used for:

- topic clustering when the PDF has no headings,
- retrieval, to find the passages that bear on a question or a learner's answer,
- marking, by comparing the learner's answer with the relevant passages and the key terms those passages contain,
- the out-of-scope decision: if the best matching passage scores below the threshold, Viva says the material does not cover it instead of answering from general knowledge.

**The model layer (optional).** When a Gemini API key is configured, Viva uses it for three things only: writing more varied questions, phrasing feedback in the learner's words, and writing in Hindi. Every prompt is built from passages pulled out of the learner's own document, and the model is told it may use nothing else. What it returns is checked before it is shown:

- a question must cite passage ids that exist, or it is thrown away and a template question is used instead;
- a mark must return a score, a feedback line and a passage id from the list it was given, or the embedding-based mark stands;
- the quote and page number shown to the learner always come from our own retrieval, never from the model's text.

**When the AI gets it wrong.** The failure modes are handled rather than hidden:

- no key, dead model, retired model name, quota exhausted or a timeout: the app keeps working on embeddings alone, and the sidebar says the model layer is off;
- a question with no citable passage is discarded;
- an answer the material does not support scores low and is shown the passage, rather than being marked wrong on outside facts;
- a document with no headings still gets topics, from clustering;
- a document Viva cannot read at all says so instead of inventing a tutor.

## Before you click

The app is hosted on Streamlit Community Cloud, which puts idle apps to sleep. If the link
shows a "Zzz, this app has gone to sleep" page, press **Yes, get this app back up!** and it
starts in about a minute. That is the host, not the app.

## Try it (what the judges will do)

1. Open the live link, leave **Sample notes** selected and press **Build my tutor**. The sample is `sample/photosynthesis-notes.pdf`.
2. Answer five questions: two well, three badly on purpose. Watch the score and the weak-topics chart move.
3. Press **Practise my weak topics** and check the next questions come from those topics.
4. Go to **Ask your material** and ask something outside the document, for example "what is the capital of France". Viva refuses and shows the closest passage instead.
5. Switch the language to Hindi and ask another question.

## Where each requirement lives

| What the problem statement asks for | Where it is | How to see it |
| --- | --- | --- |
| Take a PDF and plain text, and show the topics found in it | `viva/ingest.py` | Build from the sample, or upload a PDF, or paste text: the topic list shows each topic with its page and passage count |
| Ask questions that test understanding, not recall | `viva/questions.py` | Reason-giving, explain-in-your-own-words, what-would-happen-if, definition and spot-the-mistake questions, each citing the passage it came from |
| Mark a free-text answer with a score, what was right and missing, and a quote or page | `viva/marking.py` | Answer a question and press Mark my answer |
| A weak-topics view that moves as the learner answers, plus practise my weak topics | `viva/tutor.py`, `weak_page` in `app.py` | Answer a few questions badly on purpose, then open Weak topics |
| Say honestly when the material does not cover something | `ask()` in `viva/marking.py` | Ask your material, then ask something off-topic |
| Let the learner choose the language of questions and feedback | the sidebar select, `lang` threaded through marking and questions | Switch to हिंदी and build again |

## Explainer clips

Three topics in the sample document have a short animated explainer: the light reactions, the Calvin cycle, and the chloroplast. Each is 22 to 24 seconds, 1280x720, under 300 KB, and plays inside the app next to the questions for that topic. A topic without a clip simply shows the text view, so a missing clip can never break a session.

They are pre-rendered and committed rather than drawn on request, because Manim cannot run here: `manimpango` needs the pangocairo development headers, which are not installed on this machine and cannot be installed on Streamlit Community Cloud either, and a per-request render would be too slow to sit in front of a question. The clips are drawn frame by frame with Pillow and piped into ffmpeg, using the app's own palette, and they are regenerated with:

```bash
python tools/render_clips.py
```

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Optional, for the model layer only:

```bash
export GEMINI_API_KEY=...        # or put GEMINI_API_KEY in .streamlit/secrets.toml
```

Without the key everything above still works, in English, with template questions.

## Code map

| File | What it does |
| --- | --- |
| `app.py` | The Streamlit page: material input, practice, weak topics, ask, sources |
| `viva/ingest.py` | PDF, text and web page to sections, topics and sentences; two-column pages, running headers and hyphenated line breaks handled |
| `viva/terms.py` | Which words in a document are worth asking about |
| `viva/questions.py` | Template questions, and the model-written ones with validation |
| `viva/marking.py` | Marking an answer, and answering a free question, both grounded in retrieved passages |
| `viva/tutor.py` | Session state: question bank, attempts, weakness per topic, weak-topic practice |
| `viva/llm.py` | The optional model layer: model discovery, retries, JSON validation |
| `viva/embed.py` | The local ONNX sentence encoder |
| `sample/` | The sample document used in the demo |
| `tests/` | Tests for the keyless path: ingestion, question grounding, marking, refusal |

## Libraries and tools used

- [Streamlit](https://streamlit.io) for the app, deployed on Streamlit Community Cloud
- [ONNX Runtime](https://onnxruntime.ai) to run the encoder on CPU
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache-2.0), quantised to int8, committed under `models/`
- [Tokenizers](https://github.com/huggingface/tokenizers) for the WordPiece tokenizer
- [pypdf](https://pypdf.readthedocs.io) for PDF text extraction
- [NumPy](https://numpy.org) for the maths
- Gemini API (free tier) for the optional model layer
- No paid services, no card, no GPU

## How AI was used to build this

The rules allow AI coding assistants if the use is disclosed. This project was written with an AI coding assistant (Claude) working from the author's design, and the author reviewed, tested and deployed every part of it. The assistant also wrote the first draft of this README.

## Limits

- One document per session, and the material lives in the browser session only: nothing is written to disk and it is gone when the session ends. **Delete my material** clears it immediately.
- Marking is comparative, not authoritative: it rewards coverage of the passage's key points, so a correct answer that words things very differently from the material can score lower than it deserves. The quoted passage is always there so the learner can judge.
- The out-of-scope threshold is tuned for study material of a few pages; a very short document makes retrieval noisier.
- Hindi output depends on the model layer. With it off, Hindi templates are used and key terms stay in the document's language.
- Scanned PDFs with no text layer are rejected rather than OCR'd.

## Licence

MIT, see [LICENSE](LICENSE).
