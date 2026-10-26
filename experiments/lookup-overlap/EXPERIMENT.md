# Training a draft head to complement a lookup drafter

## The experiment, simply

Speculative decoding needs a cheap guesser. We have two:

- **The EAGLE head**: a small trained network that reads the big model's hidden state and guesses the next token.
- **The lookup drafter**: no training, no model. It looks at the last few words, finds where they appeared earlier in the conversation, and guesses whatever came next there. Free.

Today, papers that use both train the head normally and only combine the two at decoding time. We train the head *knowing lookup exists*: on tokens lookup already gets right, the head's training loss is turned down (weight 0.1, or 0), so the head spends its capacity on tokens lookup can't copy.

Then both fill one draft tree: the head's top 2 guesses plus lookup's guess. We compare against a normally trained head in the same 3-slot tree.

## Why we're doing it

- **Two copies of the same head barely help.** Every head reads the same hidden state, so a second head can only add what one bigger head could also add (the ceiling). On our stream, a 3-head set beat one of its own heads by only 0.2–0.4 points (`../online-set/`).
- **Lookup is a different source of information.** It copies from the raw text instead of predicting from the hidden state, so the ceiling doesn't bind. If it covers the head's misses, the two together can beat either alone.
- **A normally trained head wastes effort.** It learns to predict tokens lookup would have gotten for free. A head trained to complement lookup can spend that effort elsewhere.

## What points to it

**Our own measurement** (`README.md`, held-out probe of 200 GSM8K + 200 Spider prompts):

| | Head top-3 (3 slots) | Head top-2 + lookup (3 slots) |
|---|---|---|
| GSM8K, head after GSM8K training | 0.825 | 0.894 |
| Spider, head after Spider training | 0.761 | 0.837 |

- Swapping one head guess for lookup's guess adds 7–10 points at the same tree size. A second head added 0.2–0.4.
- More than half of the head's misses are copyable from context.

**The literature** (sweep in `README.md`):

- 11 papers combine lookup with a neural draft at decoding time (TreeGraft, SAM-Decoding, SuffixDecoding, Arctic, RASD, ReSpec, Graft, and others). None trains the neural draft knowing lookup is there.
- Three name it, or something next to it, as future work: TreeGraft ("combining TreeGraft with trained draft sources is therefore a natural direction for future work"), SAM-Decoding and ReSpec (a learned way to choose between the two).
- No online draft-training paper uses a lookup drafter.

## Setup

- **Stream:** the same online stream as `../online-set/`: Vicuna-7B, 100 rounds, GSM8K then Spider, same recipe and data order.
- **Arms:**

  | Arm | Weight on tokens lookup gets |
  |---|---|
  | normal head (`set` arm's head 1) | 1 (ordinary training) |
  | `complement_b0.1` | 0.1 |
  | `complement_b0` | 0 (skip them) |

- **Score:** after every round, on the held-out probe, the 3-slot hybrid tree: head top-2, then lookup's first guess not already in them (or the head's 3rd guess if lookup has none). Also the head alone, to see what complement training costs it.
- **Equal cost:** same head, same epochs, same data; only the loss weights differ.

## Results

**Baseline, normal head** (rounds 75–99, after the switch to Spider):

| | Head top-3 | Hybrid, 3 slots |
|---|---|---|
| GSM8K | 0.744 | 0.855 |
| Spider | 0.742 | 0.849 |

**Complement heads** (2026-10-25, rounds 75–99; full table in `results/complement_eval.md`):

| Arm | Hybrid 3 slots, GSM8K | Hybrid 3 slots, Spider | Head top-1 alone, GSM8K | Head top-1 alone, Spider |
|---|---|---|---|---|
| normal head | 0.855 | 0.849 | 0.572 | 0.600 |
| `complement_b0.1` | 0.857 | 0.848 | 0.555 | 0.582 |
| `complement_b0` | 0.858 | 0.843 | 0.529 | 0.545 |

- **No gain.** Hybrid coverage moves by +0.3 / −0.6 points at most, inside what one seed can tell apart. The bar was a clear margin over 0.855 / 0.849.
- **It costs the head alone** 2–6 points of top-1, so a tree that falls back to the head when lookup has nothing gets worse.
- **Likely why:** the tokens lookup gets are mostly easy tokens the head also gets, so turning them down frees little capacity. The head's misses aren't capacity-limited in a way this reweighting reaches. The hybrid's 7–10 point gain comes from lookup's slot, which training the head doesn't change.
- Same pattern in every block, including the switch to Spider (rounds 50–54).

## Caveats

- One seed, one stream.
- Coverage at one position, not accepted length or tokens per second. Published hybrids gain only 3–6% accepted length on chat and math, and a lot only on copy-heavy work like SQL, so Spider is the case to watch.
- Replay of logged text, not live tree decoding.
