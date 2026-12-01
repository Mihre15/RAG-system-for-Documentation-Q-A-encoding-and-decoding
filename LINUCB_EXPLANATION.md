# LinUCB Retrieval-Depth and Abstention Learner

## 1. Overview

This document explains how the **LinUCB (Linear Upper Confidence Bound)** contextual bandit was added to the RAG system to dynamically decide, per question, **how many passages to retrieve/pass to the generator** or **whether to abstain**.

Instead of relying solely on a static similarity threshold (`MIN_SIMILARITY = 0.5305415`) and a fixed passage count (`PROMPT_PASSAGES = 1`), the learner observes query/retrieval features and selects one of four discrete actions:

- `abstain` (`k = 0`): Return `"I don't know."` without calling `FlanGenerator`.
- `retrieve_1` (`k = 1`): Pass the top-1 retrieved chunk to `FlanGenerator`.
- `retrieve_3` (`k = 3`): Pass the top-3 retrieved chunks to `FlanGenerator`.
- `retrieve_5` (`k = 5`): Pass the top-5 retrieved chunks to `FlanGenerator`.

---

## 2. How LinUCB Was Implemented

### 2.1 Context Vector ($x \in \mathbb{R}^7$)

Before choosing an arm, `RagPipeline.ask()` retrieves `max(top_k, 5)` candidate chunks from `Index.search()` and calls `extract_context(question, hits)` in `rag/bandit.py` to build a 7-dimensional feature vector:

| Index | Feature | Description |
| --- | --- | --- |
| `0` | `bias` | Constant `1.0` intercept term |
| `1` | `top1_score` | Cosine similarity of the rank-1 chunk |
| `2` | `score_gap_1_2` | `top1_score - top2_score` (confidence margin over rank 2) |
| `3` | `score_gap_1_3` | `top1_score - top3_score` (spread across top 3) |
| `4` | `mean_top3_score` | Mean cosine similarity of the top-3 chunks |
| `5` | `query_len_norm` | `min(word_count / 20.0, 1.0)` |
| `6` | `top1_len_norm` | `min(len(top1_text) / MAX_CHARS, 1.0)` |

### 2.2 Disjoint LinUCB Selection & Ridge Regression Update

`LinUCBPolicy` (in `rag/bandit.py`) maintains separate parameters for each arm $a \in \{\text{abstain}, \text{retrieve\_1}, \text{retrieve\_3}, \text{retrieve\_5}\}$:

- $A_a \in \mathbb{R}^{7 \times 7}$, initialized to $\lambda I_7$ (`BANDIT_LAMBDA = 1.0`)
- $b_a \in \mathbb{R}^7$, initialized to $0$

At decision time for context $x$:

1. Estimate the arm's weight vector: $\hat{\theta}_a = A_a^{-1} b_a$
2. Compute expected reward: $\hat{r}_a = \hat{\theta}_a^\top x$
3. Compute UCB exploration bonus: $u_a = \alpha \sqrt{x^\top A_a^{-1} x}$ (`BANDIT_ALPHA = 1.0`)
4. Pick $a^* = \arg\max_a (\hat{r}_a + u_a)$

After receiving reward $r$:

$$A_{a^*} \leftarrow A_{a^*} + x x^\top, \qquad b_{a^*} \leftarrow b_{a^*} + r x$$

The policy state (`A`, `b`, `counts`, `total_rewards`, `alpha`, `reg_lambda`) is persisted as JSON (`index/linucb_state.json` by default) via `LinUCBPolicy.save()` and `LinUCBPolicy.load()`.

### 2.3 Reward Function & Hacking Risk

`compute_reward()` in `rag/bandit.py` implements:

$$\text{reward} = \text{base} - \lambda_{\text{tok}} \cdot \text{tokens\_used}$$

where:
- **Correct answer:** $\text{base} = +1.0$
- **Wrong answer:** $\text{base} = -2.0$
- **Abstaining:** $\text{base} = 0.0$ (and `tokens_used = 0` when the `abstain` arm is chosen)
- **Token cost:** $\lambda_{\text{tok}} \cdot \text{tokens\_used}$ (`BANDIT_TOKEN_COST = 0.001` by default)

#### Hacking Risk: "Abstains Almost Always"

Because a wrong answer scores $-2$ while abstaining scores $0$, the break-even accuracy $p$ where answering beats abstaining (even before token cost) is:

$$p(+1) + (1 - p)(-2) > 0 \implies 3p - 2 > 0 \implies p > \frac{2}{3} \approx 66.7\%$$

If the learner is uncertain or if its accuracy on a question type is below $\sim 66.7\%$, abstaining ($0$) is mathematically safer than gambling on a $-2$ penalty. Early in training, this can cause a greedy policy to collapse into abstaining on everything. LinUCB's exploration bonus $\alpha \sqrt{x^\top A_a^{-1} x}$ mitigates this early collapse by encouraging the learner to try under-explored retrieval arms (`retrieve_1`, `retrieve_3`, `retrieve_5`) before settling on `abstain`.

---

## 3. Files Changed by Folder

| Folder | File | Change | Summary |
| --- | --- | --- | --- |
| `rag/` | `rag/bandit.py` | **Created** | `LinUCBPolicy`, `ArmDecision`, `extract_context()`, `compute_reward()`, JSON persistence |
| `rag/` | `rag/config.py` | **Modified** | Added `BANDIT_ALPHA`, `BANDIT_LAMBDA`, `BANDIT_TOKEN_COST`, `BANDIT_ARMS`, `BANDIT_ARM_K`, `BANDIT_STATE_PATH` |
| `rag/` | `rag/types.py` | **Modified** | Added optional `arm` and `context` fields to `Answer` |
| `rag/` | `rag/pipeline.py` | **Modified** | Integrated `LinUCBPolicy` into `RagPipeline.ask()` and added `RagPipeline.record_feedback()` (preserving backward compatibility when `bandit=None`) |
| `tests/` | `tests/test_bandit.py` | **Created** | 11 unit tests for `compute_reward()`, `extract_context()`, `LinUCBPolicy`, abstention collapse math, JSON round-trip, and `RagPipeline` integration |
| *(root)* | `main.py` | **Modified** | Added `--bandit`, `--bandit-state`, `--feedback` to `ask` and added the `bandit-status` subcommand |
| *(root)* | `evaluate.py` | **Modified** | Added `--bandit`, `--bandit-state`, `--train-epochs`, `--token-cost` to train/evaluate LinUCB on `eval/questions.json` |
| *(root)* | `README.md` | **Modified** | Documented decisions, reward, hacking risk, how to run, test results, and team roles |
| *(root)* | `LINUCB_EXPLANATION.md` | **Created** | This explanation document |

---

## 4. Why LinUCB Is Better Than Q-Learning Here

1. **Single-Step Contextual Bandit vs. Multi-Step MDP:**
   - Each question-answering request is an independent, single-step decision: observe query/retrieval context $x$, pick one action $a \in \{\text{abstain}, 1, 3, 5\}$, receive immediate reward $r$. There are no state transitions $s \to s'$ or delayed rewards across turns.
   - Q-Learning is built for multi-step Markov Decision Processes using Bellman backups ($Q(s,a) \leftarrow Q(s,a) + \alpha [r + \gamma \max_{a'} Q(s',a') - Q(s,a)]$). Applying it here adds unnecessary bootstrapping machinery ($\gamma$, next-state max) when $\gamma = 0$ reduces the problem to a contextual bandit anyway.

2. **Continuous Context Features Without Discretization:**
   - Our context $x$ consists of continuous cosine similarity scores, score gaps, and length ratios.
   - Tabular Q-Learning requires discretizing continuous features into bins, which suffers from the curse of dimensionality and loses smooth ordering between nearby similarity scores (e.g., `0.52` vs `0.54`).
   - LinUCB directly models expected reward as a linear function $\hat{\theta}_a^\top x$ over continuous features, generalizing smoothly across unseen similarity scores.

3. **Sample Efficiency on Small Datasets:**
   - Documentation Q&A benchmarks and interactive CLI feedback typically involve tens to hundreds of queries, not millions of simulator episodes.
   - Deep Q-Networks (DQN) require large replay buffers and many gradient steps to stabilize, whereas LinUCB computes closed-form ridge regression updates in $O(d^2)$ / $O(d^3)$ with $d = 7$, converging in just a handful of observations.

4. **Principled Exploration vs. $\epsilon$-Greedy:**
   - Standard Q-Learning typically relies on $\epsilon$-greedy exploration, which wastes queries on clearly bad actions (e.g., answering with `retrieve_5` on a `0.15` cosine match) at a uniform random rate $\epsilon$.
   - LinUCB uses the uncertainty term $\alpha \sqrt{x^\top A_a^{-1} x}$ to explore *optimistically in the face of uncertainty*—focusing exploration on `(context, arm)` pairs where the model actually lacks data, and naturally shrinking exploration as evidence accumulates.
