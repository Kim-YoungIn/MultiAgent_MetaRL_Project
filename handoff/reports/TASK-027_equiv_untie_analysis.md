# TASK-027 — Equiv-Untie Results Analysis

**Status:** Proposal for Lead review. Evidence limited to the six assigned sealed CSVs; no repository files changed.
**Checks:** Three read-only `unittest` checks passed: row counts, contrast sign/interval consistency, and welfare decomposition/rate bounds. No training, source inspection, or trajectory audit performed.
**Inference:** Five training seeds per method. Part A records `n_episodes=2560`; Part B records `n_query_episodes=1280`. Episodes do not replace training seeds as replication units.
**Notation:** A=`equiv_shared_pool`, B=`equiv_shared_nopool`, C=`slot_unshared_pool_aug`, D=`onehot_s128_aug`; U=`equiv_untie_maml2`, H=`equiv_untie_head_maml2`, E=`equiv_maml2`, S=`slot_unshared_maml2`, O=`onehot_maml2`, Q=`ucb_vs_ucb`.
**Conditions:** shared=`baseline_shared_labels`; private=`independent_partner_labels`; cue=`forced_turn1_high_eq_cue`. Contrast numbers below are rounded to six decimals; Part B method summaries to three.

## Part A — Sealed mechanism ablations
Mean/median columns preserve CSV precision. Welfare includes both players; WR compares with UCB. AUC and counterpart return are rounded.

| Condition | Model | Welfare mean | Welfare median | WR | AUC | P2 return |
|---|---|---:|---:|---:|---:|---:|
| shared | A | 18.799844787688926 | 16.10000228881836 | .454 | −.090 | 9.387 |
| shared | B | 28.1337511125952 | 25.700000762939453 | .613 | −.008 | 13.950 |
| shared | C | 29.460001385211946 | 27.650001525878906 | .611 | .088 | 14.668 |
| shared | D | 21.57750083208084 | 28.450000762939453 | .523 | .049 | 10.652 |
| shared | UCB | 22.52343806391582 | 26.200000762939453 | 0 | −.017 | 11.263 |
| private | A | 22.412345053395256 | 26.400001525878906 | .507 | −.083 | 11.026 |
| private | B | 26.455548212421128 | 30.80000114440918 | .588 | .153 | 13.107 |
| private | C | 16.672500556707384 | 20.149999618530273 | .401 | −.124 | 8.042 |
| private | D | 6.307500579953194 | 2.7500001192092896 | .238 | −.158 | 3.500 |
| private | UCB | 21.959766167355703 | 26.200000762939453 | 0 | −.038 | 10.979 |
| cue | A | 44.69457281902432 | 52.80000305175781 | .804 | 1.100 | 22.356 |
| cue | B | 52.80000305175781 | 52.80000305175781 | 1 | 1.100 | 26.400 |
| cue | C | 49.020002937316896 | 50.400001525878906 | .824 | 1.066 | 24.517 |
| cue | D | 50.44000291824341 | 52.80000305175781 | .925 | 1.100 | 25.220 |
| cue | UCB | 43.730548636615275 | 43.60000228881836 | 0 | 1.100 | 21.866 |

All Part A contrasts follow. Signs are positive/negative/tied cyclic-pair counts; nominal t-intervals use df=4. Verdicts reproduce the CSV labels.

| Condition | Contrast | Mean difference | t-CI | Signs | Verdict |
|---|---|---:|---|---|---|
| shared | C−A | 10.660157 | [−0.388805,21.709118] | 5/0/0 | INCONCLUSIVE |
| shared | C−D | 7.882501 | [−5.120997,20.885998] | 4/1/0 | INCONCLUSIVE |
| shared | A−D | −2.777656 | [−13.126460,7.571148] | 2/3/0 | INCONCLUSIVE |
| shared | A−B | −9.333906 | [−16.375981,−2.291832] | 0/5/0 | SUPPORTED_NEG |
| private | C−A | −5.739844 | [−11.266588,−0.213101] | 0/5/0 | INCONCLUSIVE |
| private | C−D | 10.365000 | [7.716522,13.013478] | 5/0/0 | SUPPORTED_POS |
| private | A−D | 16.104844 | [8.233341,23.976348] | 5/0/0 | SUPPORTED_POS |
| private | A−B | −4.043203 | [−11.549814,3.463408] | 1/4/0 | INCONCLUSIVE |
| cue | C−A | 4.325430 | [−7.695896,16.346756] | 2/3/0 | INCONCLUSIVE |
| cue | C−D | −1.420000 | [−3.284584,0.444584] | 2/3/0 | INCONCLUSIVE |
| cue | A−D | −5.745430 | [−19.144539,7.653679] | 3/2/0 | INCONCLUSIVE |
| cue | A−B | −8.105430 | [−21.886875,5.676015] | 0/2/3 | INCONCLUSIVE |

**Interpretation:** Private labels descriptively reduce C by 12.788 and D by 15.270 welfare, while A increases 3.613 and B decreases 1.678. This suggests heterogeneous dependence on shared conventions; no paired condition-effect intervals are supplied. B’s perfect cue performance shows that its uncued failures coexist with successful cue-conditioned coordination. Low miscoordination alone is insufficient: private-label D has early miscoordination .084 but late mutual equilibrium only .150.
**Caveat:** Every Part A comparison uses overlapping cyclic cross-seed pairs. Even `SUPPORTED_*` labels describe nominal evidence, not independent-pair confirmation. Bootstrap-only positivity must not override t-intervals or stored verdicts.

## Part B — Against fixed UCB
Each cell is query **mean/median focal return**, ordered by K. These are focal returns, whereas self-play cells below are welfare.

| Suite | Method | K=0 | K=1 | K=4 | K=8 |
|---|---|---|---|---|---|
| unseen_perm | U | 4.206/4.000 | 5.598/4.800 | 6.319/4.800 | 6.908/4.800 |
| unseen_perm | H | 3.769/3.950 | 5.485/4.800 | 5.749/4.800 | 6.476/4.800 |
| unseen_perm | E | 3.955/4.000 | 4.938/4.300 | 4.830/4.050 | 4.697/4.100 |
| unseen_perm | S | 4.052/3.875 | 5.268/4.800 | 7.076/4.800 | 6.793/4.800 |
| unseen_perm | O | 1.350/2.300 | 3.752/4.025 | 4.717/3.950 | 5.316/4.700 |
| unseen_perm | Q | 5.296/3.000 | 10.611/3.950 | 11.186/6.000 | 11.717/6.000 |
| unseen_params | U | 3.708/2.550 | 4.690/3.600 | 5.423/3.600 | 5.161/3.600 |
| unseen_params | H | 3.074/2.400 | 3.659/3.600 | 3.865/3.600 | 4.400/3.600 |
| unseen_params | E | 3.429/2.525 | 2.951/2.700 | 2.687/2.700 | 2.659/2.700 |
| unseen_params | S | 3.533/2.200 | 3.559/2.625 | 4.339/3.000 | 4.435/2.900 |
| unseen_params | O | .410/1.150 | 2.075/2.550 | 1.967/2.400 | 2.626/2.775 |
| unseen_params | Q | 4.595/1.200 | 9.964/3.550 | 12.024/5.200 | 12.240/4.300 |
| unseen_family | U | 6.472/4.200 | 6.770/4.800 | 8.006/4.800 | 10.537/4.800 |
| unseen_family | H | 5.637/4.000 | 7.612/4.800 | 8.122/4.800 | 10.575/4.800 |
| unseen_family | E | 5.945/4.200 | 5.613/4.200 | 7.925/4.200 | 8.576/4.200 |
| unseen_family | S | 6.346/4.200 | 6.790/4.200 | 8.516/4.800 | 8.491/4.800 |
| unseen_family | O | 3.451/1.700 | 7.035/4.200 | 10.581/4.200 | 11.480/4.800 |
| unseen_family | Q | 11.204/13.100 | 17.929/19.200 | 20.120/19.200 | 21.472/26.400 |

**Statistical support:** Of 84 contrasts, 14 are `SUPPORTED_POS`, 70 `INCONCLUSIVE`; units are training seeds. The supported set is U−O and S−O at K=0 in all suites; U−E, U−O, S−O at unseen_params K=1 and 4; S−E at unseen_params K=8; H−E at unseen_family K=8. Each has 5/0/0 signs.
**Key supported effects:** U−E unseen_params K=1: +1.738945, t-CI [.617517,2.860373]; K=4: +2.735469, [.974385,4.496552]. H−E unseen_family K=8: +1.999336, [.756443,3.242230].
**Directional limits:** Every U−H and U−S comparison is `INCONCLUSIVE`; U−E is inconclusive throughout unseen_perm and unseen_family. Some nominal t-CIs exclude zero while verdicts remain inconclusive; the six tables do not document the additional decision rule, so no verdict is upgraded.
**Baseline failure:** U and H have lower mean returns than Q in all 12 cells. At K=8, U/H WRs are .402/.452 (perm), .341/.284 (params), .200/.213 (family). No Q contrasts are provided for seed-level inference. U also trails O on unseen_family at K=1,4,8, directionally.
**Costs and counterpart:** At K=8, U/H cost-inclusive focal totals are 145.773/137.611 (perm), 105.429/88.483 (params), 213.574/219.840 (family), versus Q 270.791,277.879,493.727. Corresponding U/H AUCs are .268/.255,.220/.180,.433/.425; P2 returns are 6.466/5.796,4.796/4.097,9.803/9.803. These aggregates do not isolate information gain from opponent dynamics; cumulative totals across different K also involve different exposure.

## Part B — Cross-seed self-play on unseen_family
Cells are query **welfare mean/median**.

| Condition | Method | K=0 | K=1 | K=4 | K=8 |
|---|---|---|---|---|---|
| shared | U | 13.439/7.300 | 13.920/9.600 | 16.117/9.600 | 16.762/9.600 |
| shared | H | 11.596/8.500 | 18.408/9.600 | 20.085/9.600 | 18.982/9.600 |
| shared | E | 13.317/7.900 | 13.274/7.900 | 13.249/7.900 | 13.253/7.900 |
| shared | S | 13.205/8.500 | 19.061/9.300 | 18.911/9.300 | 17.104/9.000 |
| shared | O | 9.185/9.600 | 24.715/32.200 | 25.079/32.200 | 24.935/32.200 |
| shared | Q | 21.772/26.200 | 35.818/38.400 | 40.240/51.600 | 41.505/52.200 |
| private | U | 3.639/−3.700 | 9.166/−1.600 | 1.197/−1.800 | 1.435/−1.800 |
| private | H | 3.914/−4.200 | 10.062/.350 | 7.852/−1.200 | 4.841/−1.050 |
| private | E | 7.626/.300 | 7.442/.000 | 7.521/.000 | 7.563/.000 |
| private | S | 10.095/−.500 | 8.790/−3.100 | 11.855/−2.400 | 10.630/−2.750 |
| private | O | −17.045/−16.800 | −15.215/−16.600 | −14.584/−16.600 | −14.710/−16.550 |
| private | Q | 22.497/26.400 | 38.151/38.400 | 41.625/51.600 | 43.410/52.800 |

**Cue, K=0:** U,H,E,S all attain mean=median 52.79999542236328, WR=1, AUC=1.100, P2=26.400, cumulative welfare=844.800. O achieves 43.890/52.800; Q 43.731/43.700. Five architecture contrasts are `RESOLVED_NULL` (0/0/5, CI [0,0]); superiority over O remains inconclusive.
**Verdicts:** Of 63 contrasts, 49 are inconclusive, eight positive, one negative, five resolved-null. Positive labels are U−O and S−O at all four private-label K values; the negative label is H−E at private K=0: −3.712500, CI [−5.985061,−1.439939], 0/5/0. All intervals here are descriptive because cyclic pairs share training seeds.
**Shared-label limitation:** At K=1,4,8, U trails O by 10.795,8.961,8.173 welfare; H also trails O. U−O intervals cross zero, and no H−O contrasts are supplied. H−E at K=8 is +5.729765, CI [.095076,11.364454], 5/0/0, but remains `INCONCLUSIVE`.
**Private-label degradation:** U’s K=1→4→8 welfare is 9.166→1.197→1.435; H’s is 10.062→7.852→4.841. U falls below its K=0 mean at K=4,8; H retains positive K−0 gains but negative medians. U−E at K=4,8 is −6.323203/−6.127969, both 0/5/0 and inconclusive. K-to-K decline intervals are unavailable.
**Behavior and costs:** Private U late mutual equilibrium falls .225→.0625→.0615 despite near-zero early miscoordination. At K=4/8, U WR=.0125/.0125, AUC=.238/.228, P2=−.026/−.404, cumulative welfare=13.799/21.685; H WR=.100/.050, AUC=.235/.195, P2=3.864/2.405, cumulative welfare=122.761/72.007. Positive AUC does not establish successful total adaptation.
**Shared deployment:** At K=8, U/H WR=.200/.238, AUC=.344/.382, P2=8.385/9.480, cumulative welfare=347.465/383.945; Q welfare=41.505 and cumulative welfare=959.860. Q also leads both methods’ means throughout private deployment.

## Mechanism interpretation and bounded follow-ups
- **Untying occurs numerically:** U starts with zero GRU/head divergence and acquires both after support; H retains zero GRU divergence and acquires head divergence. Across nonzero-K cells, U parameter displacement is approximately .052–.077; H .074–.100. E retains zero slot divergence despite nonzero parameter updates; S starts near GRU=14.372/head=10.567. Absolute divergence is architecture-dependent and is not a causal performance measure.
- **Coverage is insufficient:** Private U/H coverage rises from .763/.741 at K=1 to .996875 each at K=4 and 1 each at K=8 while welfare declines. U GRU divergence declines .0375→.0288→.0264; H head divergence remains .0500→.0487→.0475. Neither larger coverage nor persistent asymmetry guarantees useful adaptation.
- **Cue interpretation:** Perfect K=0 cue exploitation requires no parameter update. It supports cue-conditioned coordination capacity in the evaluated setting; it cannot establish learned acquisition of costly information.
- **Next 1:** Replicate shared/private contrasts with disjoint training-seed pairs and a preregistered primary endpoint. Falsify a robust private-label advantage if U−E and H−E at K=4 remain nonpositive or uncertain.
- **Next 2:** Evaluate fixed-query-budget K sweeps with paired support data and an update-step control. Falsify a simple excessive-update explanation if degradation persists under controlled updates; report both players and exploration-inclusive totals.
- **Next 3:** Apply the required neutral information/value audit and opponent-restored deployment to matched prefixes. Falsify an information-gain explanation if adaptation gains lack audit improvement or disappear upon opponent restoration. These tables cannot resolve diversity-versus-exposure dilution.

## Three scientific conclusions
- Against fixed UCB, untied adaptation has selective training-seed support: full untying improves over tied adaptation on unseen parameters at K=1,4, and head-only untying improves on unseen family at K=8. Broad superiority across architectures or over UCB is unestablished.
- Cross-seed coordination depends strongly on label conditions. Private labels expose substantial one-hot failure, but untied models also degrade with additional support and retain poor medians; overlapping seed pairs limit self-play inference.
- Successful forced-cue coordination and measurable slot divergence establish capabilities and parameter changes. They do not establish improved costly exploration or pure information-driven fast adaptation; dedicated information and opponent-dynamics controls remain necessary.