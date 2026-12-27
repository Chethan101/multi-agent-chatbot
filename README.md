# Nexus

A chatbot that gives a question to one, two or three AI experts, who read web
pages about it. Then it compares the facts in the answer with its sources, using
a small language model that runs on the server itself.

**Live demo:** <https://nexus-zhdy.onrender.com> (needs a password, because it
runs on a small free AI allowance; the first visit can take a minute while the
free server wakes up)

![An answer with its fact check](docs/answer.png)

## What happens to a question

```mermaid
flowchart LR
    Q[Question] --> P[Planner]
    P -->|simple| D[Quick reply]
    P -->|facts| O[1 expert writes<br/>the answer]
    P -->|several sides| X[2 or 3 experts,<br/>side by side]
    W[(Web pages,<br/>your files)] --> O
    W --> X
    X --> C[Checker]
    X --> A[Answer]
    C --> A
    D --> F[Fact check]
    O --> F
    A --> F
    F --> R[Each fact: matches, disagrees<br/>or not found, with the source]
```

1. The **planner** answers simple messages itself. For anything bigger it picks
   up to three experts, tells each one what to look at, and writes the words to
   search for.
2. The **experts** work with web pages and your files. A question for facts needs
   only one expert, who writes the answer directly. For comparisons, plans and
   advice, two or three work at the same time.
3. The **checker** reads the notes of a team for mistakes. Normally it does this
   while the answer is being written, and its notes are shown under the answer.
   With **Deep check** the experts fix the mistakes first, which takes longer.
4. The **answer** appears word by word, with numbered sources.
5. The **fact check** runs when the answer is already on the screen.

"Show work" under a question draws this for the real answer: who worked on it,
what they wrote and how long each step took.

## Where the facts come from

1. Google News, Wikipedia and two free search engines are asked at the same time,
   while the planner is still thinking ([tools.py](tools.py)).
2. A follow-up such as "check now" means nothing to a search engine. Then the
   planner's words are used, which contain the names from the chat. They are also
   used for a second search if the question itself found little.
3. A headline says that a team bought five players. Their names and prices are in
   a table further down the page. So Nexus opens the pages and picks the
   paragraphs and table rows that fit the question ([pages.py](pages.py)). This
   needs no AI call.

## The fact check

Language models state wrong facts in the same confident tone as right ones. In
a plain chat there is no document to compare them with, so Nexus looks for the
evidence itself ([factcheck.py](factcheck.py)):

1. One short AI call splits the answer into single facts ("Turing was born in
   1912", "Turing was born in London"). Advice, opinions and questions are left
   out. An answer without names, numbers or definitions is not checked at all.
   Today's date, the time and countdowns are left out too: they come from your
   own clock and a calendar, not from a web page.
2. For each fact, the best passages are picked (BM25) from the pages the experts
   read, your files, and Wikipedia articles opened for these facts.
3. A small language model for natural language inference reads each passage with
   the fact and decides: supports it, contradicts it, or neither. It runs on the
   server's processor and uses no AI quota. A match only counts if every number
   in the fact is also in the source. A table row is read as "Name Tom Curran,
   Country ENG". It can support a fact, but never contradict one, because the
   model was made for sentences.
4. When a passage contradicts a fact and no other page supports it, the big
   model is asked for a second opinion. Only if both agree, the fact is shown as
   "Disagrees", next to the sentence from the source.

| Shown as | Meaning |
|---|---|
| Matches | A source says the same. The sentence is quoted with a link. |
| Disagrees | A source says something else. Its sentence is quoted, and the confidence drops one level. |
| Not found | No passage answers it. It may still be right. |

The model is [finecat-nli-v2-s](https://huggingface.co/dleemiller/finecat-nli-v2-s)
by Lee Miller (68 million parameters, Apache 2.0). I did not train it. I
converted it to ONNX with 8-bit weights so that it fits on a free server with
512 MB of memory ([models/convert.py](models/convert.py)).

### How well it works

Tested with version 1.4 on 12 answers that Nexus gave to questions I had not used while building
the check. Then I planted 27 errors in the same answers (other years, numbers,
names and places) and checked them again ([script](eval/factcheck_eval.py),
[results](eval/factcheck_results.json)):

| | Matches / caught | Not found | Mistakes |
|---|---|---|---|
| 80 facts, answers as they are | 53 match a source (66%) | 26 (32%) | 1 shown as "Disagrees" |
| 27 planted errors | 20 caught (74%) | 7 (26%) | none confirmed |

The one mistake: Nexus wrote that Gustave Eiffel built the framework of the
Statue of Liberty. Wikipedia says so too, but the check stopped at a passage
that credits another engineer, Joachim Giæver.

Version 1.5 reads more of each page. I compared both versions on the same facts,
but without the AI steps, so these numbers do not fit the table above:

| | Version 1.4 | Version 1.5 |
|---|---|---|
| 80 facts: match a source | 48 | 51 |
| 23 planted errors: contradicted by a source | 17 | 20 |
| 23 planted errors: wrongly confirmed | 1 | 1 |

The wrongly confirmed one is that Turing introduced his universal machine in
1956. A sentence about Claude Shannon and that year misled the small model.

The small model alone judged 87% of 1,475 test pairs from
[VitaminC](https://huggingface.co/datasets/tals/vitaminc) correctly. It was partly
trained on this kind of data, and its makers report 81% on a larger sample.

These samples are small, so read all numbers as rough.

## Run it on your computer

You need Python 3.12 or newer and one free key.

```bash
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env           # macOS/Linux: cp .env.example .env
python server.py                 # or double-click start-nexus.bat
```

`.env` stays on your computer and is never sent to the browser:

```ini
LLM_PROVIDER=google_genai        # or groq, or demo (no key, sample replies)
GOOGLE_API_KEY=...               # https://aistudio.google.com/apikey
# GROQ_API_KEY=...               # https://console.groq.com/keys
# APP_PASSWORD=...               # asks visitors for this password
# FACT_CHECK=off                 # turns the fact check off
# WIKI_CONTACT=https://...       # your site: Wikipedia then allows 200 requests a minute, not 10
```

The server prints an address for the computer, one for phones on the same
Wi-Fi, and a QR code. If a phone cannot connect, allow Python in Windows
Firewall or set the Wi-Fi network to Private. Anyone on the same Wi-Fi can use
the app and your key unless you set `APP_PASSWORD`.

To keep it on a phone: in Safari tap Share, then **Add to Home Screen**; in
Chrome tap the three dots, then **Install app**.

Without the web page:

```bash
python factcheck.py "The Eiffel Tower was completed in 1899."      # only the fact check
python -m agents.pipeline "Compare solar and wind for a village" --web
python -m unittest discover tests                                  # needs no key and no internet
streamlit run app.py                                               # simpler Streamlit version
```

## Put it online

| | Works while | How |
|---|---|---|
| Render | always (free plan, sleeps after 15 minutes without visitors) | below |
| Cloudflare tunnel | your computer is on | install `cloudflared`, then run `start-public.bat` |

Set `APP_PASSWORD` first. A public link without a password lets strangers use
up your AI quota.

For Render: fork this repository, then choose **New +**, **Blueprint** and the
fork on <https://render.com>. It reads [render.yaml](render.yaml) and asks for
`GOOGLE_API_KEY` and `APP_PASSWORD`. `python make_space.py` builds a clean
folder in `dist/deploy/`, without any keys, for hosts that take an upload.
`deploy-online.bat` sends it to Hugging Face Spaces, which needs a PRO account.

## Files

```
server.py            web server: streams what the agents do, takes uploads
agents/              planner, experts, checker, answer, and their prompts
factcheck.py         the fact check
models/              the small model, and the script that converts it
tools.py             web search (Google News, Wikipedia, five engines), source numbers
pages.py             reads web pages and Wikipedia articles, finds the parts that fit
rag.py               PDF and text files: passages, embeddings, FAISS
llm.py               AI providers, backup models, sample replies without a key
web/                 the page: plain HTML, CSS and JavaScript, no build step
eval/  tests/        measurements and automatic tests
app.py               Streamlit version
Dockerfile render.yaml make_space.py deploy_space.py public.py *.bat    hosting and launchers
```

## Speed

Measured with version 1.4 and `gemini-3.5-flash-lite` on the free tier, single
runs on my laptop:

| Question | First words | Complete |
|---|---|---|
| "hello" | 0.7 s | 0.8 s |
| "What is the capital of Japan?" | 0.9 s | 0.9 s |
| "Compare renting vs buying a home" (2 experts, web) | 3.6 s | 4.2 s |
| "Who was the first streamer to finish GTA 6?" (1 expert, web) | 4.7 s | 5.3 s |

Since version 1.5 a question like the last one needs two AI calls instead of
four, because its only expert answers directly.

Free models sometimes take 10 to 20 seconds to start. If a model has not written
a word after 2.5 seconds, the next one is asked too, and whoever starts first
writes the reply. The slow one is then asked last for two minutes, and for longer
if that happens again.

The fact check comes after "Complete" and took 2 to 12 seconds, mostly waiting
for Wikipedia.

## Limits

- The fact check only knows what it can find. Local news, private facts and
  brand-new events often end as "not found".
- The small model reads English. It cannot calculate: "over 34,000 runs" is not
  confirmed by "34,357 runs", and a fact that needs two sources at once ends as
  "not found".
- Without `WIKI_CONTACT`, Wikipedia allows only 10 requests a minute. If several
  people ask at once, more facts end as "not found".
- Gemini's free tier allows a limited number of requests a day for each model,
  and is sometimes busy. Then Nexus switches to a backup model, and goes back by
  itself when the limit is reset. Only if all of them refuse, it shows a clearly
  marked sample reply.
- Free web search is unreliable from shared servers. Then the experts say that
  they could not confirm something.
- Some pages cannot be read, because they need a sign-in, refuse programs or are
  put together in the browser. Then only their short preview is used.
- There are at most two rounds of search. The experts do not browse further on
  their own.
- Nobody checks the notes of a single expert. The fact check still reads the
  answer, and **Deep check** always asks the checker.
- With Groq, file search uses simple word matching, because Groq has no
  embedding service.
- Chats are saved in the browser. Uploaded files are kept in the server's
  memory and are gone after a restart.

## Why it is built this way

- **The fact check comes after the answer**, so nobody waits for it.
- **The fact check never rewrites an answer.** An earlier version corrected wrong
  facts by itself. In tests it also "corrected" right ones, such as "northern
  Karnataka" to "east-central". AI answers contain few wrong facts, so even 1%
  false alarms would do more harm than good. Now the reader sees both sides.
- **The small model compares, the big one only splits and gives a second
  opinion.** Letting the big model judge every fact would use up the free quota,
  and it would be checking itself from memory. This way a check costs one or two
  short calls.
- **Single facts instead of whole sentences.** One long sentence often holds
  four facts, and hardly any passage supports all four at once. With whole
  sentences most of them ended as "not found".
- **"Not found" is never shown as wrong.** The right page may just not have
  been read.
- **A reply that breaks off is continued.** Streams from a free AI service
  sometimes stop in the middle of a sentence. Nexus asks for the rest once,
  instead of showing half an answer as if it were complete.
- **The planner hands out the tools**, instead of letting each expert decide in
  a loop. The number of AI calls stays small and predictable.
- **Several free search engines are asked at once** and the first good result
  is used, because each one alone fails too often.
- **The date comes from the user's own clock.** Servers run on UTC, so just
  after midnight in India they would still say yesterday.
- **Text from web pages and files is marked as data**, and the agents are told
  to ignore instructions inside it.
- **Keys and model names stay on the server.** If a provider fails for good,
  the log has the reason with the key removed, and the visitor sees a plain message.
- **If the checker's reply cannot be read, the answer goes through.** A
  formatting slip should not block it.
- **No framework in the browser.** The page is three files, and the text of an
  answer is escaped before it is shown.

## Credits

Fact-check model: Lee Miller, Apache 2.0 ([details](models/factcheck/README.md)).
Typeface: Overpass by Red Hat, SIL Open Font License ([text](web/fonts/OFL.txt)).
