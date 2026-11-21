# Indirect lead overview

Written 2026-10-24. These are leads the papers do **not** state. Each one is my inference from what a paper reports, so none of them is a stated open problem.

Each entry gives:
- the paper's own words, so the inference can be checked
- the inference itself, marked as mine

Whether a later paper already did any of these was not checked.

## 1. Serve online-trained drafts as a merged tree instead of averaging their weights

**What the paper says:** TAPS (arXiv 2603.27027, March 2026), offline, with two specialist drafts:

> "When separate specialists are already available, keeping them separate and composing them at inference time is much more effective than collapsing them into one averaged checkpoint. The weight-space baseline is useful precisely because it fails"

**My inference:** Ens-EAGLE (OnlineSPEC, ICML 2026) serves its online heads as one weight-averaged head. TAPS's result suggests that serving them together in one tree could do better online too. TAPS only tested offline specialists.

## 2. Train a second draft to cover the first draft's likely rejections

**What the paper says:** D²SD (arXiv 2606.04446, June 2026) names the problem of drafts making the same mistakes:

> "the error homogeneity of resampling branches from the same DFlash forward pass"

It answers with a structurally different second drafter trained from random prefix lengths:

> "we introduce a structurally distinct VP-Drafter (Variable-Prefix Drafter) trained to produce continuations from any prefix length within the block"

**My inference:** D²SD makes the second drafter different by architecture and by where it starts, not by training it on the first drafter's failures. Training the second drafter on the positions where the first one is rejected is the proposal's idea applied to D²SD's setup.

## 3. Mix a generic draft with specialist drafts

**What the paper says:** HedgeSpec (arXiv 2510.20064, October 2025), Appendix D.5, compares one draft trained on all domains with a set of per-domain drafts:

> "the jointly trained drafter performs comparably to expert drafters trained in single domain such as math, biology, chemistry, and MedQA, while we do observe performance drop in domains like python, CNN_DM, SQL in this experiment. The reasons require further investigation"

> "a generically trained model can itself serve as one candidate within this pool alongside specialized drafters."

**My inference:**
- The paper flags the per-domain drops as needing investigation. That part is stated, but it is about a single generic draft, not about training an ensemble.
- The lead I infer is to train a generic head and specialist heads together so the specialists cover the domains where the generic one drops. Their SQL drop is relevant to our Spider stream.

## 4. Drafter selection when both the input and the drafts are changing

**What the paper says:** MetaSD (arXiv 2604.05417, 2026) treats the input changing over time as open, but its drafts are fixed:

> "developing MAB algorithms specifically tailored to the non-stationary nature of language generation."

**My inference:** in online training the drafts themselves also change every round, so each draft's payoff shifts for two reasons at once: new kinds of input and its own updates. That is the situation where Ens-EAGLE's Hedge locked onto one head. No paper in this set studies selection among drafts that are being trained.

## 5. Graft online-trained heads into one tree

**What the paper says:** TreeGraft (arXiv 2608.26112, August 2026) states that combining its method with trained drafts is future work. That part is a direct lead.

> "Combining TreeGraft with trained draft sources is therefore a natural direction for future work."

**My inference:** the part TreeGraft does not say is to use drafts that keep training online, so the shared tree has to adapt as the drafts change. Its scheduler is fitted offline:

> "Fitting an Offline Value System"

So it was not designed for drafts that change over time.
