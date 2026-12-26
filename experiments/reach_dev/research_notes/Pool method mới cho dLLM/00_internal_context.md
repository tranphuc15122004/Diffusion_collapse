# Internal context (read first)

**Goal.** Training-free decoding methods, specific to masked diffusion LMs (LLaDA-8B-Instruct, Dream-7B), that give more distinct CORRECT
answers over K=8 parallel draws without losing accuracy. Same weights, same 32 forward passes per draw, 64-token canvas, 2 commits per step.
Task: CoverageQA (short answers, many valid ones); also open-ended chat and short instructions. Paper target: ACL 2027 theme track on homogenization.

**What we measured**
1. Diversity is decided at the FIRST answer token (head). Two correct draws with the same head are the same answer in >99.7% of pairs; with different
   heads they differ in 90-99%. Positions >=1 add almost nothing on short answers.
2. The default confidence order commits ~61 of 64 positions as EOS before the head opens (step ~31 of 32). Opening it earlier (LFstart2: a small probability
   floor on the leftmost mask from step 2, head at step ~17) adds distinct answers at equal hit count; accuracy vs default is mixed (-2.8 to +4.1).
3. HNR = LFstart2 + when a draw commits its head, it is pushed away from heads other draws already committed, inside its own nucleus (T=0.6, top-p 0.95).
   Recall@8 +3 to +5.6 points over the published TLC, highest of all arms on both models; costs ~1-3 accuracy points vs its host. No setting of published
   Self-Repulsion beats it on both axes, but it does not beat Self-Repulsion either. Works only if draws commit heads at different steps.
4. Law-preserving coupling (stratified head): +0.75 recall for free, but ceiling min(1, K p_g) is only ~+0.05 groups higher.
5. Every global head-temperature, soft penalty, cap or gate slides along ONE frontier (~0.13-0.15 groups per accuracy point).
6. A non-modal head is correct only ~50% of the time at every concentration level; the modal head 71-72%. p_top does not tell safe from unsafe questions.
   Before the token is drawn, no label-free timing signal beat chance by much (AUC 0.54-0.56); after it is drawn, AUC 0.70-0.75.
7. A few questions flip to one strong wrong answer; they carry nearly all the accuracy loss.
8. Selection on 30 questions / 1 seed does not replicate (rank correlation ~0).

**Already tried and rejected (do not re-propose as is):** floors/clocks/stability gates for when to open the head; Gini, entropy, KL or TV triggers;
risk budgets; head temperature hot or cold; soft penalties; relative-probability gate; cold tail; order mixing 4+4; subtracting the blank-canvas prior
(helps nothing on open chat; equals guidance with a masked answer); admitting tail tokens that persist over two steps; stop-token exemption;
adjacent-pair delay (PCD); Latin hypercube over all positions.

**Known closest prior art:** TLC/TCT 2604.09921, TPP/EGI 2609.34509, Fork-dLLM 2609.39859, Self-Repulsion 2609.39560, ODD 2603.04893, D5P4 2603.19146,
TAPS 2601.22629, HEX, dVoting 2602.12153, IMH 2604.00375, SR-SMC 2602.01849, Order-Token Search 2601.20339, TReASURe 2509.23146, arithmetic sampling
2210.15458, DAST 2609.33038, QuasiMoTTo 2607.01179, SimpleStrat 2410.09038, Diversity-steered sampling 2510.21310.
