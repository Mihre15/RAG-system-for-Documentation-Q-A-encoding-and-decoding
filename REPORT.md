# Documentation question answering

A small retrieval-augmented generation (RAG) system for a fictional
product, Northstar Notes. The documents in `docs/` are sample data
written for this project. They are not a real product's manual.

The course brief supplied with the request was still placeholder text,
so this report covers the four pieces that were asked for: the program,
the evaluation, the README, and this write-up.

Every number below comes from a run on this machine on 12 November 2026.
The raw files are `eval/last_results.json` (the prompt the code uses
now) and `eval/numbered_prompt_results.json` (an earlier prompt, kept
so the failure is on record). If a figure is not in those files or in
the commands described here, it was not measured.

## Problem

A person has a folder of documentation and a question. Two failure
modes matter.

The first is a confident answer that the documents do not support.
The second is a shrug when the documents do contain the answer.

RAG splits the job. Search finds a few passages. A language model
writes the reply from those passages, or the program refuses before
the model is called. The refusal in this project is the sentence
`I don't know.`

## The picture, before the machinery

Think of a library.

Encoding is the card catalog. Each passage gets a card, and the
question gets a card written in the same handwriting. You do not read
every book. You compare cards.

Decoding is the librarian. They read the book page the catalog pointed
at, and they answer in a sentence. They are not allowed to wander into
the stacks and guess. If the closest card is about the wrong subject,
the rule is to say "I don't know" rather than let the librarian invent
a fact.

That librarian is a small model. The evaluation shows they sometimes
read the right page and still say the wrong sentence. The catalog and
the librarian are separate, and the results below keep them separate.

```mermaid
flowchart LR
  docs[Markdown HTML PDF] --> text[Plain text]
  text --> cards[Passages]
  cards --> mini[MiniLM encoder]
  mini --> index[Vector index]
  question[Question] --> mini
  mini --> search[Cosine search]
  index --> search
  search --> gate{Best score at least 0.5305415?}
  gate -->|no| idk[I don't know]
  gate -->|yes| prompt[Prompt with the nearest passage]
  prompt --> t5[FLAN-T5 decoder]
  t5 --> answer[Answer plus the passage id]
```

## Architecture

| Step | Code | What it does |
| --- | --- | --- |
| Load | `rag/loaders.py` | Markdown as text, HTML with the head/script/style removed, PDF text via pypdf |
| Chunk | `rag/chunking.py` | Paragraphs, then a 500-character cap |
| Encode | `rag/embeddings.py` | MiniLM, one vector per passage and per question |
| Search | `rag/store.py` | Cosine similarity, top 3 |
| Gate | `rag/pipeline.py` and `rag/threshold.py` | Refuse if the best score is below the cutoff |
| Decode | `rag/prompt.py` and `rag/generator.py` | FLAN-T5-small writes the sentence |
| Cite | `rag/pipeline.py` | The citation is the passage that was put in the prompt |

`python main.py search` stops after the gate, so encoding and retrieval
can be shown without the language model. `python main.py ask` continues
into decoding.

The index is reused until the files or the chunking settings change.
A SHA-256 fingerprint of the document text is the change detector.
It is not a security control.

## Corpus

Five files, all fictional:

- `docs/getting-started.md`
- `docs/commands.md`
- `docs/storage.md`
- `docs/limits.html`, including a `<script>` whose text must not be indexed
- `docs/backup.pdf`, a one-page file written by `scripts/make_backup_pdf.py`

That PDF script is sample-data plumbing. It is not part of the RAG
design. After `pypdf` extracts the text, a PDF is just another string.
`tests/test_loaders.py` checks that the five backup sentences come
back out, and that the HTML loader drops the script and the stylesheet.
Those tests passed.

The final index has 16 passages. Character lengths were 60 minimum,
122.0 mean, 265 maximum. Counts: getting-started 4, commands 4,
storage 4, limits 3, backup 1. The backup page is short, so it stayed
one passage. The string `3 megabytes` was not in any passage
(`decoy_in_index` is false in `eval/last_results.json`).

## Encoding

The embedding model is `sentence-transformers/all-MiniLM-L6-v2`.

Why this one: it is open, it runs on CPU, and it is a standard small
model for semantic similarity. A paid API is not required. A bag-of-words
method would also be free, but it would not be the encoding step this
project has to show.

The model maps a string to 384 numbers. The same model encodes passages
and questions. Vectors from two different models are not comparable.
That is why a change of embedding model forces a new index.

On the question "What pip command installs Northstar Notes?" the first
eight values, rounded to four decimals, were:

`-0.0004, -0.0181, -0.0457, -0.0632, -0.0193, 0.0628, -0.0670, -0.0191`

The full vector is in `eval/last_results.json` under
`first_question_vector_first8`. The dimension recorded there is 384.

Sanity check in the same file, using cosine after normalization:

- The string `backup notes` encoded twice: cosine 1.0
- `backup notes` against `photosynthesis in algae`: cosine 0.02878684550523758

Same text points the same way. Unrelated text does not. That check does
not prove the model understands documentation. It checks that the
vectors this code searches with behave like normalized embeddings.

This MiniLM encoder is not the encoder inside FLAN-T5. MiniLM builds
the catalog. FLAN-T5 has its own encoder that reads the prompt, and a
decoder that writes the answer. Those are different parameters and a
different job. Mixing the two names up is the easiest way to mis-explain
this project.

## Chunking

Authors already break text into paragraphs, so the first cut is a blank
line. A heading is a bad catalog card on its own, so a block shorter
than 40 characters is glued to the next block. `MIN_BLOCK_CHARS` is 40
because the headings in this corpus are shorter than that and the
fact-bearing sentences are longer. That is a fit to these files, not a
universal constant.

A paragraph longer than 500 characters is windowed, with 80 characters
of overlap, and the next window is moved forward to a word boundary
when it would otherwise start mid-word. Overlap exists so a sentence
that lands on the cut is not the only copy of itself.

Why 500 characters: three windows of that size, plus a question, are
meant to fit in FLAN-T5's 512-token input. In the final run the prompt
never used three passages (see Decoding), and the longest prompt was
121 tokens, so the cap was not under pressure here. No passage in this
corpus was long enough to be windowed. The overlap code is tested in
`tests/test_chunking.py` on a synthetic long paragraph. It was not
exercised by the Northstar files.

Markdown is not rendered. A heading such as `# Commands` stays in the
passage. That helped retrieval and, later, hurt one answer. See D2
below.

## Retrieval

Search is cosine similarity. Each vector is rescaled to length 1, and
the score is a dot product. Cosine ignores how long the arrow is and
keeps the angle. The index normalizes again so a caller that forgets
still gets cosine. Doing it twice does not change the direction of a
non-zero vector.

`TOP_K` is 3. The corpus has 16 passages, so 3 is enough to see whether
the right fact is the nearest card or only the second or third. It is
not a tuned optimum. In this run, every hit was at rank 1. Hit@1 and
hit@3 are the same number, 11 out of 12 answerable questions. Top-3
did not rescue the one miss.

A hit means the expected snippet, a short quote that really is in the
files, appears in one of the top 3 passages. It does not grade the
sentence the model wrote.

Direct questions, which reuse words from the documents: 8 out of 8
hit at rank 1.

Paraphrases: 3 out of 4 hit at rank 1. The miss is P4, "Can I turn my
notes into a web page?" The supporting sentence is "Export to HTML is
not available." The top passage was the getting-started introduction
at cosine 0.512841. The HTML export sentence was not in the top 3.
MiniLM did not connect "web page" to "HTML" on this question. I am
not claiming it never could. It did not here.

## The cutoff

If the best cosine is below `MIN_SIMILARITY`, the program says
`I don't know.` and does not call FLAN-T5.

The rule that picks the cutoff is in `rag/threshold.py`. It was written
before these scores were measured, and the unit test locks the
arithmetic so a later urge to "fix" the rule would have to edit the
test too. The rule:

- Open the gate only when the question is answerable and the snippet
  was retrieved.
- Try cutoffs that sit between the observed top scores.
- Keep the cutoff with the most correct yes/no decisions.
- If two cutoffs tie, keep the higher one, which prefers refusal.

On these 16 questions the rule returned 0.5305415, with 13 of 16
decisions counted correct. That is the midpoint of U1 (0.527536, an
unanswerable price question) and P2 (0.533547, a retrieved backup
fact). I copied that number into `rag/config.py` and did not nudge it
afterward. `evaluate.py` checks that the constant still matches the
rule, and on the final run it did.

This is not an unbiased estimate. The cutoff was chosen on the same
16 questions I am reporting. A held-out set of 16 would be too small
to pretend otherwise, so I did not split them and then talk as if the
split was a benchmark.

What the cutoff gives up, on this list:

- D8, "Does Northstar encrypt pack files?", retrieved the right PDF
  passage at 0.488256 and the system still said "I don't know."
  The fact was found. The gate threw it away.
- P3, the Python-version paraphrase, retrieved the right passage at
  0.464164 and was also refused.
- U3, "Who founded Northstar Notes?", has no answer in the documents,
  but its top score was 0.607797, so the gate opened.

Lowering the cutoff enough to keep D8 would also open the gate for the
price question U1 (0.527536) and for the P4 miss (0.512841). The rule
counts those as worse than refusing D8. I agree with that preference
for this assignment, because a made-up answer is the failure the
refusal is there to prevent. It does mean the system sometimes refuses
when the page is sitting at rank 1.

## Decoding

The generator is `google/flan-t5-small`, on CPU, greedy
(`do_sample=False`, one beam). Greedy decoding is there so the same
question produces the same sentence on a second run. I did not compare
it with sampling.

FLAN-T5 reads the prompt with its own encoder and then the decoder
emits answer tokens one at a time. `torch.no_grad()` is used because
nothing is being trained. Special tokens such as the end marker are
stripped by the tokenizer.

The prompt does not ask the model to invent a citation. The citation
printed by `ask` is the passage the program inserted. If the model
refuses, or if the gate never called the model, there is no citation.
A citation means "this text was in the prompt," not "the model proved
the claim."

### First prompt

The first prompt numbered passages `[1]`, `[2]`, `[3]` and put all
three retrieved passages in the context. The full run is
`eval/numbered_prompt_results.json`. The model often answered with a
label. Recorded answers include:

- D1: `[1]`
- D7: `[3]`
- U1 with the gate forced open: `[3]`

A few answers were useful anyway. D5 was `No`. D6 was `20000 characters`.
With the gate forced open, the model abstained on 0 of 4 unanswerable
questions.

I changed the prompt because of that run. The shipped prompt asks for
one short sentence, does not number the passages, and includes only
the nearest passage (`PROMPT_PASSAGES = 1`). Retrieval is still top 3,
so the evaluation can still see rank 2 and rank 3. The final numbers
below are a second full run, not a hand edit of the first file.

### Final prompt, final answers

`eval/last_results.json`. Scores in the table are rounded to three
decimals. Exact values, and the full answer strings, are in that file.
"Called" means FLAN-T5 ran.

| ID | Question, shortened | Score | Hit | Called | Answer |
| --- | --- | --- | --- | --- | --- |
| D1 | pip command to install | 0.903 | 1 | yes | `pip install northstar-notes` |
| D2 | command that lists notes | 0.749 | 1 | yes | `# Commands` |
| D3 | how the list is sorted | 0.545 | 1 | yes | `by the time the note was last modified, newest first` |
| D4 | where notebooks are stored | 0.726 | 1 | yes | `Northstar inside your home directory` |
| D5 | stored in a database? | 0.810 | 1 | yes | `no` |
| D6 | maximum note length | 0.781 | 1 | yes | `20000 characters` |
| D7 | error when a note is too long | 0.782 | 1 | yes | `Note size` |
| D8 | are pack files encrypted? | 0.488 | 1 | no | `I don't know.` |
| P1 | attach an image? | 0.681 | 1 | yes | `No` |
| P2 | back up onto a USB stick | 0.534 | 1 | yes | `To copy a notebook to a USB drive, run northstar pack backup.nsb.` |
| P3 | which Python version | 0.464 | 1 | no | `I don't know.` |
| P4 | turn notes into a web page | 0.513 | miss | no | `I don't know.` |
| U1 | monthly price | 0.528 | n/a | no | `I don't know.` |
| U2 | video chat | 0.482 | n/a | no | `I don't know.` |
| U3 | who founded it | 0.608 | n/a | yes | `a command-line notebook` |
| U4 | maximum photo upload | 0.358 | n/a | no | `I don't know.` |

A mechanical check, not a human grade: of the 9 answerable questions
where the model was called, the expected snippet appears inside the
answer string in 4 (D1, D3, D6, P2).

My reading of the other five, which is a reading and not a second
metric: D5 `no` and P1 `No` answer the yes/no question without quoting
the sentence. D4 names the folder and the home directory but does not
contain the exact snippet "folder named Northstar". D2 and D7 are
failures. D2 returned the Markdown heading `# Commands` because that
heading was glued onto the passage for retrieval. D7 returned `Note size`,
which is the HTML heading glued onto the paragraph that also contains
`NOTE_TOO_LONG`. The model preferred the heading.

### What the model does when the gate is forced open

On the four unanswerable questions, with `use_gate=False`, the model
abstained 0 times. The recorded answers were:

- U1, the price: `$9.00`
- U2, video chat: `no`
- U3, the founder: `a command-line notebook`
- U4, photo upload: `20000 characters`

`$9.00` is not in the documents. The model invented a price. `20000
characters` is in the documents, but it is the note-body limit, not a
photo-upload limit. The nearest passage for U4 was the note-size
paragraph, and the model copied that fact onto the wrong question.
`no` for video chat is a guess. Nothing in the corpus says whether
video chat exists.

The normal path refused U1, U2, and U4 because of the score cutoff.
It did not refuse U3. The founder question cleared 0.5305415, the model
was called, and it answered `a command-line notebook`, which is a
phrase from the introduction and not the name of a founder.

That is the important decoding result. The sentence "say I don't know"
in the prompt did not make this model refuse. The refusal that worked
was the numeric gate, and the gate is wrong when a distractor scores
higher than some true hits.

The longest prompt in the final run was 121 tokens. FLAN-T5-small's
input limit is 512. Nothing in this run was truncated for length.
`passages_that_fit` still drops the weakest passage if a future
document would overflow. With `PROMPT_PASSAGES = 1` there is only one
passage to drop.

## Evaluation

Questions live in `eval/questions.json`. There are 8 direct, 4
paraphrases, and 4 unanswerable. That is a toy set. It can show that
the pipeline is wired up. It cannot support a claim about "accuracy
on documentation" in general.

Retrieval, from the final run:

- Hit@1: 11/12 answerable questions
- Hit@3: 11/12
- Direct: 8/8
- Paraphrase: 3/4
- The script tag decoy was not indexed

Gate, using the precommitted rule at 0.5305415:

- 13/16 decisions matched "open only if the fact was retrieved"
- Unanswerable questions refused by the score alone: 3/4
- Retrieved hits that the score threw away: 2 (D8 and P3)

End to end, including the model's own failures and the gate:

- Unanswerable questions where the system said "I don't know.": 3/4
- Answerable questions where the system said "I don't know.": 3/12
  (D8 and P3 were retrieved and refused; P4 was not retrieved)
- Model refusals with the gate forced open: 0/4

`python -m unittest discover -s tests` passed, 22 tests, on this
machine the same day. Those tests do not download models. They cover
chunking, HTML and PDF loading, cosine search, the abstention gate
with fake vectors, the prompt layout, and the cutoff arithmetic.

### Timing on this machine

Platform string recorded in the results file:
`macOS-26.3.1-arm64-arm-64bit`. Python 3.9.6.
Packages: sentence-transformers 3.4.1, transformers 4.57.6,
torch 2.8.0, numpy 2.0.2, pypdf 5.9.0.

Wall clock, from the terminal, not a microbenchmark:

- The first `evaluate.py --retrieval-only`, which downloaded MiniLM,
  took 372.5 seconds. I did not split download time from load time.
- The first full `evaluate.py`, which downloaded FLAN-T5-small and
  used the numbered prompt, took 514.0 seconds. Inside that process,
  constructing the generator took 500.2 seconds. That figure includes
  the weight download. I did not time the download alone.
- The final full `evaluate.py`, models already cached, took 15.9 seconds.
  Of that, the results file attributes 10.689 seconds to constructing
  the embedder, 2.191 seconds to constructing the generator, and
  0.055 seconds to loading the existing index. The 0.055 seconds is
  not the cost of embedding the corpus.

A separate timing after that, with the model already cached, which I
did not write into the JSON: loading MiniLM took 9.067 seconds,
chunking the files took 0.054 seconds, and encoding the 16 passages
took 0.144 seconds. The matrix shape was `(16, 384)`.

Every Python process also printed a urllib3 warning that the system
Python 3.9 is linked against LibreSSL, and urllib3 v2 wants OpenSSL
1.1.1 or newer. The runs finished anyway. I did not change the
interpreter to silence it.

## Limitations

- Sixteen questions, and the cutoff was fit to those same sixteen.
- FLAN-T5-small does not follow "say I don't know." With the gate
  open it invented `$9.00` for the price.
- Gluing a heading to a paragraph helps search and gives the model a
  short string it can emit instead of the fact. D2 and D7 show that.
- `PROMPT_PASSAGES = 1` means the other two retrieved passages are
  visible in `--verbose` and in the evaluation, but the model never
  reads them. A better model might use them. This one was worse when
  I tried.
- The PDF result is one generated page with a text layer. A scanned
  PDF with no text layer would index as empty. I did not try one.
- Character windows are not token windows. This corpus never hit the
  window, so I have no measurement of overlap quality on real text.
- No comparison with BM25, no reranker, no second embedding model.
- Greedy decoding was not compared with sampling.
- Only macOS arm64 and Python 3.9.6 were run. The Windows commands in
  the README were not run.
- `HF_HUB_DISABLE_TELEMETRY=1` is set as a best-effort request. I did
  not capture network traffic, so I cannot claim the download was
  silent apart from fetching the weights.
- I did not audit the model licenses beyond using the public Hugging
  Face weights named above. Both model cards are the place to check
  before redistributing the weights. This repository does not contain
  the weights.

## Future work

If the assignment were extended, the next experiments, in order, would
be: a larger open model such as `google/flan-t5-base`, still local; a
cutoff chosen on one question list and reported on another; and a
chunker that keeps headings for the embedding but does not leave them
as the first line the decoder sees. A BM25 baseline would show how
much of the 8/8 direct hit rate is just shared words. I have not run
any of those.

## How to reproduce

From the project root, with the virtual environment in the README:

```bash
python -m unittest discover -s tests
python evaluate.py
```

`evaluate.py` prints the hit counts and writes `eval/last_results.json`.
If `MIN_SIMILARITY` in `rag/config.py` no longer matches the rule, the
script warns and still uses the constant. It does not edit the file.
