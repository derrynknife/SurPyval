2026-12-10: #1509 finished by parent: PR #1625 merged (4e00e77), #1509 closed. Do NOT restart #1509.
#1624 added maintainer principle "correct answers first, speed-ups second" to DECISIONS.md (10 Dec).
Hourly check trigger trig_01WcjpAUwxLj8ttfQA9FTXGL is DISABLED (usage 97%).
Open WIP branches: #1623 fix/hf-after-data-1623 4f592ddc; #1599 fix/1599-panel-cycles-study 940ef874; #1615 3d0fafe0 (2 tests fail; decision 8 partly).
Bounds plan: Reliafy/planning#1091 (drafts comment 7553673297); D1-D5 pending.

## 14:10 10 Dec
- #1655 merged by the parent → dev 22211c01. #1631 closed by hand. Nits filed as #1657.
- Bounds 10 (#1639) running in session_01L6RpnXML3HSBsh1WcUYZ3t (Opus). Three PRs (a/b/c); it hands each head to the parent.
- #1660 (12c) merged → dev f6130b6e. #1641 stays open for the CoxNPMLE LR, after #1629.
- #1569 baseline saved to b1569_baseline.txt, for the Bounds 0 session after #1629 merges.
- #1665 (#1627) merged → dev 65e167b5; #1627 closed.
- 15:33: maintainer said yes to #1628; started in session_01L6RpnZ14go6aAkEVDKGKRH, handing its head to the parent. Weibull-30 recorded as a strict SHORTFALL (maintainer, 10 Dec) plus a new BCa study; relayed to Bounds 1.
- #1666 (#1628) merged → dev bfec02ed; #1628 closed.
- #1659 (#1599) merged → dev fb96c71b; #1599 closed. #1621 not superseded (see message to parent).
- #1621 cut to the warning fix (revert + dev merge; force-push refused), head 029ab6cd, sent to the parent. check_bias moved to PR #1668 (56f1a00a), waits on decision 11.
- #1621 merged → dev d7528ce4. #1668 waits on decision 11.
- #1663 → dev c7c363f5, #1667 → dev fc5bd159 (Bounds 10 a and b). Part c to include the HPP-cause cif_cb; it closes #1639.
- #1669 → dev ed5614a6; #1639 closed. Leftovers #1670, #1671 (Normal tail, correctness) and #1672 (Gumbel conformance) assigned to the Bounds 10 session (session_01L6RpnXML3HSBsh1WcUYZ3t).
- #1673 → dev d69b7d2d; #1670 closed.
- #1675 → dev 0a65d9bd; #1671 closed. #1674 awaiting a dev merge.
- #1674 → dev 6dd6bef1; #1672 closed. Bounds 10 session done (all its follow-ups merged).
- #1678 (test_662 wording) merged. Bounds 1 PR2 at 35c5196, waiting on BCa/LogNormal-30/table runs.
- #1654 (Bounds 11 parts 1-2) merged at bf97b3dc. Part 3 waits on Bounds 1 PR2.
02:24 11 Dec check: B0 judge runs (j4_*) in background since 00:26 after container restart; B1 calib7 queue since 00:37 after restart. Both idle-waiting on jobs, nothing to hand over.
02:26 B0 judge partial: LND mu_coef_0 1e-10 lower old D-crit -4.68 (short), new -3e-10; WeibullFrailty alpha 1e-10 upper old -1.121 (short), new +5e-12. Still running GammaFrailty, JointFrailty p7, LNFrailty, rest LND, WPTC.
03:20 B1 BCa study 2 passed: lfp_edge 0.861/0.928 (8 cells in rule), lognormal_lfp 0.900/0.953; BCA_SHORTFALL empty; 2h43m. Next plain_families BCa then xp confirm.
03:24 check: B0 and B1 alive (updated 02:26/03:20). One-line status sent to parent.
03:30 Parent relayed maintainer: start B3-B8 + follow-ups session (#1649,#1650,#1657,#1658) only after both B0 and B1 merge (parent will tell me). Briefs drafted in briefs/full_*.txt; trigger prompt updated.
03:31 Parent approved briefs and sequencing as drafted; will signal when second engine merges.
03:41 Maintainer on #1677: not a release blocker; ordinary issue after correctness work; changelog Known limitations entry stays. Removed from waiting list.
03:50 B0 ETA: LND+WPTC ~04:40; WF done; LNF ~06:40; GammaFrailty and JointFrailty no ETA (JF maybe 10h+). After-steps ~4-5h. Recommends cap GF/JF judge at 12:00 UTC, PR ~11-12 UTC with GF/JF pending. Awaiting B1 ETA.
03:52 B1 ETA head 07:00-08:00 UTC. Sent both ETAs to parent with decision: cap B0 GF/JF judge at 12:00 UTC (recommend yes).
03:51 Parent accepted B0 cap: PR ~12:00 UTC with GF/JF pending; merge-before-landing is maintainer's call (parent asking). Told B0.
03:52 B1 BCa study 3 passed (21/21, 0.883/0.944); all BCa pass; dev merged e37f8d6; confirm running; handover ~06-07 UTC. Told parent.
03:56 B1 decision (mine): option B, SHORTFALL strictness gap (bare xfail / per-check sets) is a PR2 leftover + issue, fixed first in PR3. Briefs updated to require per-(check,cell) SHORTFALL.
03:56 Parent overrode: SHORTFALL per-cell fix goes in PR2 (option A). Told B1. PR2 now ~08-09 UTC.
04:02 B1 option A done at 8300fb8 (per-(cell,level) SHORTFALL, worse-than-recorded, raises=KnownShortfall); confirm runs at 8300fb8 to ~06:10; handover ~07:00. Issue #1679 filed — close by hand after PR2 merges.
04:45 B0: WPTC confirmed; review found 2 important edge-limit bugs + silent-edge (3), fixed; re-recording snapshot; asked to diff judged values vs new snapshot, re-judge moves >1e-6, list status changes; calib cells may be pending at 12:00. Parent told.
04:46 Parent: won't merge B0 with calibration cells pending (must be on merged head). Told B0 to prioritise cells over GF/JF chains (SIGSTOP), run at final head.
04:58 B0 head 33c055a (review fixes pushed; 108 LR tests pass). Running snapshot re-record, 4 calib cells serially at 33c055a, LNF chain; GF/JF paused.
04:50 B0 cell 1/4 regression #583 PASSED at 33c055a (Wald 0.8970, LR 0.8930 vs 0.90±0.0385, 127 s). shared_frailty gamma running.
04:55 B0 cells 2,3 PASSED at 33c055a: shared_frailty gamma (pooled 0.9533/5, bias & se/sd in tol), lognormal (pooled 0.9500/3). joint_frailty running.
06:30 B1 PR2 = #1680 head 8300fb8 (verified dev contained, clean). Opened #1681 (5a5ed28) fixing dev test_no_issue_numbers (cox_npmle '(#1650)'). Both sent to parent. B1 starting PR3.
06:31 #1680 merged dev 13339346; #1681 merged dev 8c44d200. #1679 closed. Waking B11 for #1640 part 3.
06:32 B11 part3 started on dev 8c44d20 branch bounds/11-bootstrap-band; I approved option A (HW weight, Akritas 1986; EP-shape bootstrap a documented gap), shared refit helper must be bit-identical.
06:40 B1 PR3 branch bounds/1c-nonparametric-case-bootstrap head 63992ab (on dev 8c44d20): ICR/Dabrowska/CoxNPMLE/Cox param_cb onto percentile_interval; keeps non-finite refits; edits cox_npmle.py (overlap w/ B12 LR, #1650) — told to keep local.
06:55 B11 part3 at 53e85e9, calib running (n=30/100, 500 reps, seeds 213/214). Filed #1682 (Turnbull HW/EP band refuse w/ interval rows) -> decision to parent. B11 refuses only bootstrap band on Turnbull.
06:58 B0: LNF mu 1e-10 two-sided upper confirmed (old D-crit -4.30, new -9e-9). Snapshot 33c055a vs 8560e0d: 59/60, no value moved; 3 ExpoWeibull closed->open (values inf/0 unchanged, now warn). joint_frailty calib cell running 2h.
07:25 B1 PR3 = #1683 head 3a7e8d5 (dev contained, clean). Held back: no-max refits enter at optimizer stop value (~±17) -> asked to map to ±inf (Heinze&Schemper 2001), SE inf/refused; count nan tau drops. Not yet sent to parent.
07:25 B0 snapshot 33c055a complete 60/60, no value moved; only 3 ExpoWeibull closed->open. Final checks running; joint_frailty calib 2.5h.
07:35 #1683 head e7b6b1b (±inf runaway, SE inf, tau count) verified, sent to parent. B1 filing follow-up for #1680 parametric no-max refits.
07:34 B1 filed #1684 (parametric/regression no-max refits -> ±inf). Parent asked for evidence on #1683's ~17 upper end; B1 investigating profiles.
07:52 B0 backing out fix (3) (broke #1417 flat-gamma test; edge silent when reading below crit near edge). Agreed w/ conditions: DECISIONS+test; re-run _likelihood_ratio calib cells incl joint_frailty at new head. Parent told.
07:38 B0: condition-as-stated infeasible (brentq never sees low readings); agreed plain rule (levelled-off below crit = edge, unsolved crossing no evidence, silent; DECISIONS row + #1417 test).
07:40 #1683 refit4 (17.84) confirmed separated (monotone profile); runaway test fixed to use profile curvature when unconverged; head 9843f26; cox_npmle & interval_cox calib re-running. Parent told; wait for numbers.
07:45 B0 head 0e2df6d (fix 3 backed out). Calib re-running; PR ~10:30-11:00; joint_frailty 4-6h -> mergeable ~12-14 UTC. Parent told.
07:49 B0 at 0e2df6d: 3 quick cells PASSED identical to 33c055a. joint_frailty started 07:49 (4 workers). LNF chain paused. Module tests show some failures mid-run — investigating.
07:58 Maintainer: coverage studies no longer gate bounds merges (release run only). Told B0 (stop JF cell, GF/JF/LNF chains 'not judged', DECISIONS row), B1 (#1683 merges on unit/conformance), B11. Briefs rewritten.
08:03 #1683 merged; #1630 closed. Only B0 gates the seven sessions.
08:09 B0: module failures were wall-clock budgets under load (pass quiet); outside_data 61; snapshot bit-identical; DECISIONS row added; test_options running; told to merge dev 634d1dc + review delta.
08:14 B0: test_options 1898, doctests 88, review clean (3 nits fixed); merged dev 634d1dc -> afc8921; re-running overlap tests then PR.
08:17 B11 PR #1685 head 0f137d7 (bootstrap band; n=30 cells strict SHORTFALL; Turnbull refused). Not on dev 634d1dc yet (clean merge) — asked to merge dev and resend.
08:30 #1685 head 144b86f verified (dev 634d1dc contained, clean) -> parent.
08:32 #1685 merged (dev 08ee938); #1640 closed. B0 PR #1686 afc8921 conflicts with dev (DECISIONS.md) — asked to merge dev and resend.
08:43 #1686 head 7cbc231 verified (dev 08ee938, clean) -> parent.
08:45 #1686 merged dev c15e0f4; closed #1629 #1573 #1581. Starting 7 sessions.
08:46 Seven sessions started (Opus, dev c15e0f4):
- B3 #1632 session_01L6RpnZBRHMXVHf4PEQbqQQ
- B4 #1633 session_01L6RpnX8qwhHa1EWZczXAaQ
- B5 #1634 session_01L6RpnZhR5tMhexdrCqxh8T
- B6 #1635 session_01L6RpnWqZtJYYKwash6xhFM
- B7 #1636 session_01L6RpnWggbbzrXMeBGXXbzv
- B8 #1637 session_01L6RpnZbiXPhbs3ZakwVFSY
- BF #1657/#1649/#1650/#1658 session_01L6RpnXxfZ6pTfTV1bYyqbc
B0 sent #1569 baseline; B12 woken for #1641 CoxNPMLE LR.
08:48 Plans in: B3 (3 PRs: cs/mean boot; MPP/Bernoulli; rmst LR + D4), B4 (3 PRs), B6 (likelihood_extreme->profile_bounds first), B8 (rename PR-A first). B0 #1569 at d4b3ab21, snapshots 1-2h. B12: #1656/#1653 merged; #1641 decision A/B/C sent to parent (rec A).
08:47 B5 plan: PR(a) renewal/LV/JM onto profile_bounds, JM delta Wald, D2 refusals; N keeps exact integer LR set.
08:48 B12 option A drafted (uncommitted) in bounds/12e-cox-npmle-cb-lr; holding for parent's decision.
08:49 B7 plan: one LikelihoodRegion over copula+margins; LR via profile_bounds; closed forms (bivariate normal rho profile). Approved: refuse LR on IFM with estimated margins (Joe 2005/2014) — proposed DECISIONS row.
08:49 BF #1657 plan: _bound_label from fitter repr; 'pivotal' listed where applicable; Dabrowska tau wald reason. All 7 sessions reported plans.
08:53 BF #1657 at 9e61133 (510 unit, 78 doctests); conformance/review in flight; reading #1649 (R emplik installed).
08:55 B5 found profile_bounds bug: edge estimate on log coord -> false 'levelled off' -> [0,inf] silently (GeneralizedRenewal kijima ii, expect 0.1406). B0 told to fix first (issue+small PR); B5 interim keeps _profile_end for that param + strict xfail.
08:56 Parent: engine fix must test #1417 + kijima q together, check all finite-end params (offsets, lfp_p, zi, cure, q-repair) and list them; relayed to B0.
08:57 BF #1649 definitions approved (censored EL, chi2(1) Zhou, Zhou&Yang 2015 recursion, emplik constants).
08:58 B0 filed #1687; fix bounds/edge-start-walk: levels_off/converged require deviance risen > _LR_NOISE; kijima-II -> 0.14065382; full snapshot after #1569 snapshots (~1h).
08:58 B4a: Mixture LR+bootstrap(label align), Equivalence onto profile_bounds (old k bounds to 8 digits); registry+reference tests next.
09:01 B0 #1687: combined test passes on branch; edge sweep: only kijima-II changes. Approved filing separate issue for offset estimate AT first failure -> nan.
09:02 BF #1649: inner equation = masses sum to 1 (KKT), matches el.cen.EM2 + SLSQP; kmc1d root wrong far from est. Approved.
09:04 B8 rename PR #1688 head 5209743; awaiting test_options.
09:05 B0 filed #1689 (offset estimate at first failure -> nan). #1687 LR tests 158/159, one failure under load being investigated.
09:06 B3 D4 offset gamma Wald: approved Smith 1985 gate (shape>2; LogNormal always), unclamped + warn if past min(x).
09:08 B3: jackknife guard on units approved, conditional on per-unit leave-one-out weighting (test vs E&T 14.15 + expanded rows). B6 a1 committed 45c5c31 (likelihood_extreme removed; conformance 474).
09:11 B7 committed c8a9189 locally; 17 closed-form tests pass; review running.
09:14 B0 #1687 pushed 49fb0d0d (gate |D_i-D_0|>noise after offset-lognormal regression); 160 LR tests pass; told to open PR now, review, snapshot pending (prioritise over #1569).
09:15 #1690 (fixes #1687) open head 49fb0d0d; review running; snapshot pending after #1569 snapshots (28/32).
09:20 B3 all kinds implemented c6ea73d (local); jackknife already per-unit, guard fixed; single PR ok.
09:24 #1690 review: gate alone left 119/900 closed-form profiles wrong; added strict slowing test (no noise slack) -> 0/900. 342 tests pass; 35 new fail on dev. Snapshot next (4 cores free).
09:25 hourly: all 9 active children alive (B12 blocked on #1641 decision; B8 idle awaiting test_options for #1688).
09:31 Maintainer #1641: option B (build all: constrained NPMLE solver shared with #1650; root-n chi2; current-status D at tabulated levels; mixed refused). Relayed to B12 and BF.
09:36 B12: Banerjee D only proved w/o covariates; Cox = conjecture -> decision to parent (rec refuse). Root-n chi2 citation unverified (M&vdV 1997) — B12 searching; solver proceeds.
09:36 B5(a) code done with #1687 interim + strict xfail; conformance+review running.
09:38 #1691 (B4a) head fdff652 verified -> parent.
09:38 #1691 merged (parent). Matrix: 66 gaps left. #1641 item 3 with maintainer; B12 holds item 3.
09:40 #1692 (closes #1657) head fd664e1 verified -> parent; filed issue for no-data refusals.
09:41 #1692 merged; #1657 closed. #1693 scope += 7 self-naming classes; BF does it before #1649.
09:47 #1694 (B6 a1) head 17acaa9 verified -> parent. BF #1693 at 2c456aa under review; then #1649.
09:48 #1694 merged. Filed #1695 (PCR LR CIF speed ~9s/pt; regression ~85s/pt).
09:54 Maintainer: #1682 refuse HW/EP bands on Turnbull w/ interval/left rows (keep when =KM) -> assigned to B11. #1641 item 3 refuse (current status w/ covariates) -> B12.
10:00 #1690 head 8898392 (rule: infinite edge requires shown slowing beyond noise; finite edge as dev). Asked fresh adversarial review. Full snapshot running ~3h. #1569 snapshot in: some 0.05-level moves ~1e-6..2e-6 to judge later.
10:04 #1690 adversarial review: scoping = symptom branch. Decision A/B/C to parent; I recommend B (direction-based gate), B0 recommended A. B0 sketching B on side branch.
10:06 B12 solver done (SLSQP agree 6e-13); root-n LR = KM EL at zero covariate. Asked for covariate-case citation (MvdV 2000 JASA, Kosorok 2008, ABGK) or honest docstring + parent decision.
10:07 B6 #1696 (a2) head 0397f67, clean but dev c56a374 not contained -> asked to merge dev.
10:08 B12: no verifiable source for root-n chi2 w/ covariates. Told to ship PR1 (solver + lr refused everywhere, chi2 internal tested), Part of #1641. QUEUED decision for parent: citation (after #1690 A/B/C).
10:09 B12 937527d: root-n LR offered with 'assumed with covariates' docstring; alt (refuse) ready as switch. PR to open 'Part of #1641'. Decision queued for parent after #1690.
10:11 B5: JM LR = exact union over N (Lambert W), hull - approved. Filed #1697 (nuisance at edge, ARI rho=1) and #1698 (one-sided alpha 0.5 nan). Both for B0 after #1690; B5 interim xfails + refusal.
10:12 B0 sketched B (leaves-edge scope; slowing between walked points): fixes reviewer cases 1-2, 3 was overflow artefact. Sent to parent to inform decision.
10:15 #1696 head 7075c2b verified -> parent.
10:15 parent asked #1696 product-region vs joint profile; relayed to Bounds 6, awaiting answer
10:16 Bounds6: #1696 lr is joint profile (SLSQP 3.8414588 both ends); relayed to parent, offered rename of 'product region'
10:16 #1696 MERGED dev 98c2339 (Part of #1635, nothing to close). Bounds 6 told: rename product_region->joint region in next PR
10:18 Bounds5: JM hull NTDS 0.2 lower 0.01621 correct (gap ~0.019-0.0209), accepted; PR after targeted runs
10:21 Bounds3 PR #1699 head b2706f8 (closes #1632) verified, sent to parent
10:22 #1699 MERGED dev 361ac1c; #1632 closed; filed #1701 (lr_cost wall-clock); follow-ups to mark DECISIONS MPS/MSE/MOM bootstrap accepted
10:22 Bounds0: B pushed bounds/edge-start-walk-b@71495e9 (620 pass); #1690 snapshot 11/60; #1698 diag (crit 0); #1697 not reproducible -> asked Bounds5 for exact repro
10:23 Bounds5 sent #1697 repro to Bounds0 (GeneralizedRenewal data; alpha lower 0.973 vs 0.6349); told to comment on #1697
10:23 Bounds5 commented on #1697 (corrected data)
10:24 HOURLY: B8 idle since 09:03 and B4 idle since 09:35 (both had ended their turns) -> nudged (B8: #1688 test_options result + dev merge, then part a; B4: start part b). B7 PR #1700 open (head 2486563, rechecking). B12, B11, B5, B0 and Follow-ups working. B3 done.
10:25 B4 plan b1 (EH, RP) then b2 (Frailty, PO, CoxFrailty, CoxME); approved; boundary chi-bar rule clarified
10:29 B8 #1688 head 4a0fcb6 verified, sent to parent; B8 starting part (a)
10:30 B0 #1697 root cause (L-BFGS-B stalls at zero-likelihood step), fix NM continuation, alpha lower 0.6349311; told separate PR
10:30 parent: #1688 switch to FutureWarning via renamed_value, drop proposed row; relayed to B8
10:30 B7 PR #1700 head eeabc88 (closes #1636) verified, sent to parent
10:31 #1700 MERGED dev 923e710; #1636 closed; filed #1702 (IFM verified off max) -> B7 with DECISIONS accepted row
10:32 B7 #1702: within OPTIMUM_GTOL documented tolerance (NM defaults); A (document) vs B (tighten copula) sent to parent, rec A
10:35 parent: #1702 = A (document); relayed to B7. #1690 is with the maintainer (per parent)
10:35 sent parent #1641 root-n decision (1 offer w/ caveat vs 2 refuse w/ covariates; rec 2)
10:35 B0: #1703 (closes #1697) open head 3995bad, LR set running, snapshot queued; #1698 fix ready (d_hat > crit) -> told open PR; #1690 snapshot 40%, decision with maintainer
10:39 B4 b2 variance-component edge: (1) chi2_1 conservative vs (2) invert chi-bar at 0; sent to parent rec (2)+follow-up; B4 holding edge rule
10:39 parent: #1633 b2 edge = (2) chi-bar inversion, + Frailty/SharedFrailty follow-up; relayed to B4
10:41 MAINTAINER: #1690=B (B0: make B the head via read-tree commit, fresh review, re-record snapshot); #1641 LR only where proven (B12 push switch + DECISIONS); fixed-grid Turnbull band not wanted
10:41 B4: edge rule (2) identical numerically to chi2_1 profile (continuity); accepted docs-only + tests; Frailty follow-up dropped (docstring in b2); told parent
10:41 parent agreed B4 edge docs-only
10:43 B7 PR #1704 head 377551c (closes #1702) verified, sent to parent
10:43 #1704 MERGED 2883f22; #1702 closed; option C not tracked
10:43 assigned #1701 to B7
10:44 B0 #1703: GeneralizedGamma offset 99% lower nan -> -inf (limit taken, D 4.51<6.63) expectation moved; accepted w/ comment/body/xfail checks; awaiting full SHA
10:44 #1703 fd69df3: DECISIONS conflict with dev 2883f22 (after #1704); B0 asked to merge dev
10:46 B0 #1690 now B head f48c7b5 (read-tree commit), review + B snapshot running; #1703 dev merge still owed
10:49 #1690 B broken by review (R1 87/360 first-step plateau; R2 logit towards edge); options B'/C/D sent to parent (rec C); B0 holding, sketching C; #1703 dev merged tests running; #1698 485 pass, PR opening
10:50 B0 PR #1705 head 17bf7cc (closes #1698) verified, sent to parent
10:50 #1705 MERGED abc958d; #1698 closed; #1690 C with maintainer, hold
10:51 #1703 a052ad8 conflicts with dev abc958d (#1705); B0 asked to merge
10:51 B0 C sketch on bounds/edge-walk-c (13 lines); sweep: no false edges, 48+ inf/nan tails -> open w/ warning; C snapshot running; relayed to parent
10:56 B8 (a1) committed fed2291; mean/rmst bootstrap tau gap decision -> parent (rec C: tau inside data + A residual); B8 holding mean/rmst
10:57 B6 PR #1706 head 7e84a78 (#1635 b) verified, sent to parent; B6 continues b2, c
10:57 B7 PR #1707 head e516901 (closes #1701) verified, sent to parent
10:58 #1706 MERGED (dev f725d85). B6 context low -> created Bounds 6b session_01L6RpnWpPSPxw4tr6E9fjWw (brief briefs/full_b6b.txt) for b2+c, incl parent's truncation question; asked B6 short answer. #1703 head 148f73a sent to parent (clean vs f725d85). #1707 sent.
10:59 #1707 MERGED b82ca2d; #1701 closed. #1703 NOT merged (parent corrected) - conflicts with b82ca2d, B0 merging. B6 answered truncation (only no-move truncated resamples dropped, unmeasured) -> B6b to measure
11:01 Follow-ups PR #1708 head 6ff0121 (closes #1693) verified, sent to parent; #1649 PR next
11:02 #1708 MERGED 76b7ad0; #1693 closed; follow-ups to do leftover tiny PR after #1649
11:03 B6b: truncation leave-out = fitter refusal, 0/20000 on registers; panel zero-move kept (0-0.25%, 15.8% small fixture); plan approved; side finding (panel runaway flagged unverified) offered to parent as issue
11:04 filed #1710 (panel runaway unverified); Follow-ups PR #1709 head 7078c54 (closes #1649) clean vs dev 76b7ad0, sent to parent; still owed: #1703 head (B0), #1688 FutureWarning head (B8)
11:05 #1703 5693207 conflicts changelog vs dev 76b7ad0; B0 re-merging; asked parent to merge #1703 first
11:06 B11 #1682: approved (A) refuse band with finite tr (only-where-proven rule)
11:07 parent: #1703 merges first, then #1709 (no new head if clean)
11:07 B12 #1641: rule applied (lr only proven KM case), solver stall bug fixed, branch cad6331, second review + conformance running; PR next
11:11 #1703 head e4aba5e dev-contained clean -> parent to merge first
11:11 #1703 MERGED bf08009; #1697 closed; #1709 needs dev merge (Follow-ups); tell B5 drop interim ARI refusal
11:14 B5a: dev bf08009 merged, #1697/#1698 interims dropped, #1687 xfail stays; queue on a6d2d77; PR within the hour
11:20 B4 PR #1711 (b1) e6e1a3f conflicts DECISIONS vs bf08009; asked merge + constant-covariate leave-out fraction
11:21 #1709 head ff6ac50 dev-contained clean -> parent
11:21 #1709 MERGED 7f38633; #1649 closed
11:24 HOURLY: nudged B8 (#1688 FutureWarning still owed), B11 (#1682 PR), B0 (#1689 while waiting); assigned B7 #1684. B6b working (b2 tests, c), B4 b2/b1 merge, B5 queue, B12 PR blockers, Follow-ups #1693 follow-up. Open PRs: 1711, 1690, 1688, (1668, 1616, 1569 parked)
11:25 B11 #1682 not idle: bbcf1ef, tests running, PR after dev merge
11:25 B8 said proceeding (A) on rmst -> told NOT, split out; #1688 first
11:26 B7 #1684: approved keep fit's own runaway verdict per param, map to limit; no calibration
11:26 B0 #1689: unbounded lik at offset shape<1 -> approved refuse (1), message points to how='MPS' + bootstrap (Cheng&Amin)
11:33 MAINTAINER #1690 = C; B0 to make edge-walk-c head + review + snapshot + DECISIONS/changelog; B5 informed
11:35 B4 #1711 head 0e4c9e9 clean, sent to parent with leave-out rates (32% for 1-unit dummy) + question a/b
11:36 B6b b2 committed, review running; c stacked, msm 1.7.1 refs; expm speed note added to #1695
11:36 #1711 MERGED ff77cc0 (Part of #1633). Parent: leave-out (b) narrowed (all-0 dummy -> per-param missing; constant non-0 -> drop) -> B4 follow-up
11:37 B0: C on #1690 branch (unpushed), dev merged, snapshot 104/120, LR set running; #1689 implemented 19 tests, wider set running
11:42 MAINTAINER #1637 rmst bootstrap = C + A residual; relayed to B8
11:42 B4: leave-out (b) built into b2 (0d19d0e, dev ff77cc0), tests on lung ECOG etc; b2 queue running, PR next
11:50 B12 PR #1713 (Part #1641) 3cde24a + Follow-ups PR #1712 (#1693 follow-up) 09c67ba: both clean vs ff77cc0 and each other; sent to parent
11:53 #1713 MERGED ccee203, #1712 MERGED 98de5fd. Follow-ups: start #1650 + _bound_label. B12 asked to write handover comment on #1641 then stop
11:53 B12 done; handover comment on #1641 posted; stopped
11:55 Follow-ups #1650: approved (a) Keiding-Gill Wald no-cov, (b) refuse w/ cov (Rennert&Xie, no variance est), (c) _bound_label
12:01 B0 PR #1714 (closes #1689) 59e5668 clean vs 98de5fd, sent to parent
12:01 B6b c: msm ref initially short (optimiser), generator fixed w/ deviance check; matches 0.822697863; targeted run + b2 review running
12:05 B11 PR #1715 (closes #1682) 2aaf148 clean vs dev, conflicts w/ #1714 DECISIONS; sent to parent
12:06 #1714 MERGED 7ab6b05; #1689 closed; filed #1716 (gamma bootstrap, rec A refuse); B0 follow-ups queued after #1690
12:07 parent #1716: keep gamma bootstrap + Uniform-style warning w/ count; commented on #1716; B0 after #1690
12:10 B7 #1684 side-rule decision (R sign of coord at stop vs Alt) -> parent, lean R
12:11 parent #1684: R + diverging-only, non-diverging per-param missing, >50% missing refuses; relayed to B7
12:12 B6b applying limit test (#1710 fixture) to b2; running
12:15 #1690 C fails 8 real-model regressions (noise roots far out on plateaus); C1+C2 rec -> parent/maintainer; B0 to send snapshot list; doing #1716 + shape>1 msg meanwhile
12:15 C snapshot 53/60: noise roots in 6+ families; sent list to parent; C1+C2 rec
12:19 MAINTAINER #1690 = C1+C2 with 6 checklist items; relayed to B0
12:22 B0 PR #1717 (shape>1 msg) 3b699f5 clean, sent to parent; B0 -> #1690 C1+C2 then #1716
12:22 #1715 head 98e17ac clean (also w/ #1717) -> parent
12:23 #1717 MERGED 7f8285a; #1715 clean vs it -> told parent; LogNormal Hill note -> B0 with #1716
12:24 #1715 MERGED 53155fc; #1682 closed
12:24 HOURLY: #1688 still 4a0fcb6 -> 3rd nudge B8 (priority next); nudged B5 (PR a), B4 (b2 PR), B6b (b2). B7 #1684 writing docs; Follow-ups #1650 mypy; B0 #1690 C1+C2; B11 done. dev 53155fc
12:26 B11 done/stopped. B8: #1718 (a1) conflicts with dev (_bands.py, #1715) + must use FutureWarning; #1688 still owed. Spawned Bounds 8b session_01L6RpnXzDod1htB3SkTSewo for #1637 (b)+(c) (brief briefs/full_b8b.txt). #1719 (closes #1650) conflicts DECISIONS -> Follow-ups merge. B6b b2 review fixes, expm stiffness note added to #1710. B4 b2 sweep 3 failures being diagnosed.
12:26 B5a: container reclaimed twice killed queue; 2792 passed on a6d2d77; merged dev 519ef87; queue ~25 min then PR
12:27 B8b plan approved (3 PRs: AJ+RS, Cox family, JointModel+refusal audit)
12:29 #1719 head 80d2590 clean, sent to parent
12:30 #1719 MERGED 9d6107d; #1650 closed; follow-ups to add conformance case after #1658
12:32 B7 #1684: sign rule not unit-invariant (review); R' (likelihood-oriented ray probe) vs Alt (coeffs only) -> parent, lean R'
12:33 parent #1684 = Alt (coeff sign rule; others missing per param, >half refuse); relayed B7
12:34 #1690 C2 as worded fails (smooth precision-loss roots); C2' (B0, convergence test) vs C2'' (mine, no edge w/o limit) -> parent/maintainer; B0 building C1 + two-route confirmation meanwhile
12:34 parent: two-route may not reject NB precision root; B0 to test (C1 off), else extended-precision check
12:35 B0 traces: IG frailty/CrowAMSAA flat then arithmetic wall ~1e150; two-route useless; proposal C1+ (declare limits) + C2'' + extended-precision root check -> parent
12:36 B0 NB 50-digit: true profile flat at Poisson limit; C root representation artefact; ExpoWeibull mu root confirmed in 40 digits. Proposal C1+ + mpmath root check + C2'' -> parent
12:37 B7 sent R'' sketch (crossed); told Alt stands, R'' recorded as considered in PR body
12:49 B8b rmtl tau question -> applied maintainer's rmst rule (refuse at tau>=max, residual counted)
12:50 B5 PR #1720 (Part #1634) conflicts w/ dev 9d6107d -> merge. dev fails test_no_issue_numbers (mixture_cure #1708 -> Follow-ups tiny PR; multistate _bounds -> B6b b2 removes)
12:55 B5 PR #1720 head 1d1e54c clean -> parent; B5 on part (b)
12:59 #1720 NOT merged: #1687 strict xfail XPASSes on head; B5 to investigate
13:04 #1720 head 199cfe4 (xfail at q=0 exactly; platform-sensitive) -> parent; B0 told test over q-hat set
13:05 #1720 MERGED d4a8c46 (Part #1634)
13:06 B0: q-hat=0 step-size bug (held coord first step); fix approved into #1690; C2 decision still pending
13:07 Follow-ups PR #1722 (issue-number fix) 44e5d95 clean -> parent
13:07 #1722 MERGED d54705e
13:08 B0 #1690 local: dev merged, B5 xfail -> pass, q-hat param test passes; waiting C2
13:12 B8 unresponsive to #1688 (long turn). Reassigned #1688 to Follow-ups (superseding PR). B8 told: leave #1688, fix #1718 FutureWarning+merge, #1721 dev merge, a2 per ruling
13:17 B4 PR #1723 (b2) 2cdf293 clean -> parent; B4 on (c) degradation
13:18 B6b PR #1724 (b2) 6af1c3a clean vs d54705e & #1723 -> parent; removes issue-number line
13:19 #1723 MERGED 11eebce; CoxME cluster def decided; filed #1726 (frailty/CoxME coef LR) -> B4 after (c)
13:20 B4 (c): approved DegradationModel cb lr refusal + B4 files follow-up issue; rest proceeds; FutureWarning
13:21 Follow-ups #1658: approved refusal (Wellner&Zhang, no variance est); closes #1658 on top of #1725
13:21 #1725 (supersedes #1688) 0efb885 clean -> parent
13:22 #1724 MERGED ca3d93f; issue-number test green
13:23 #1725 MERGED 1d04eb3; #1688 closed by parent
13:24 HOURLY: nudged B8b (PR1), B5 (part b). B0 #1690 waiting maintainer C2; B4 (c); B6b c; B7 Alt; B8 a2 + #1718/#1721 owed merges; Follow-ups #1658. dev 1d04eb3
13:25 B8b PR1 review fixed, opening soon; B5 part b plan approved (+exact HPP enumeration test)
13:25 B4: no GAPS dict, DECISIONS gap row; FutureWarning for analytic. Posted gaps summary on #1602
13:33 Follow-ups PRs #1727 (closes #1658) 72999d2 + #1728 (conformance case) da4163e clean -> parent; follow-ups list done
13:36 B5b: CrowAMSAADiscrete parametric bootstrap -> deprecate one release (FutureWarning) per D2; B5b LR/boot built, tests passing
13:37 #1727 MERGED e186dd7; #1658 closed. #1728 had 48 .mypy_cache files -> follow-ups remove + gitignore. Other PRs clean. ADD junk-file scan to spot-check
13:37 B5b ChangePoint conditional-on-tau approved; CrowAMSAADiscrete deprecation flagged to parent
13:37 parent: CrowAMSAADiscrete parametric bootstrap KEPT; relayed B5; filed #1730 (parametric bootstrap for single-series, maintainer)
13:38 B7 PR #1731 (closes #1684) 875221a needs dev merge; 2 maintainer points (unnamed stop values; alpha_coef -inf) -> parent
13:38 B4 c1 rulings applied (FutureWarning, gaps, #1729 filed); c1 queue+review running; c2 next
13:38 parent #1731: split rule (a) coef-only ray -> sign inf, others keep; (b) any non-coef -> whole refit missing; relayed B7
13:39 #1728 head 2acac22 clean, 5 files -> parent
13:39 #1728 MERGED 4e5fb22. Follow-ups list complete.
13:40 Follow-ups stopped (context); #1710 unassigned, notes in coord_state. dev has no '#1635 part b2' (follow-ups claim stale)
#1710 notes: reproducer test_a_runaway_refit_enters_the_bound_at_its_limit (20-unit recovery panel, 15.8% no healthy->dead); fix in ParametricPanelMultiState._fit_panel verdict, use #1683/#1684 runaway logic; expm slow (~0.6 s/call under load).
13:43 B5b: deprecation reverted, ChangePoint boot refused (single system), exact HPP enumeration test, 0% leave-out on 7 fleets; release_time_cb parametric -> left, noted on #1730
13:44 B6b PR #1732 (closes #1635) 40c38d2 clean; sent back to apply per-param aliased-covariate rule
13:46 B8b: PR1 queue running, PR2 built (CoxPH vs R to 1e-7, 0/500 leave-out); context heavy -> finish PR1/PR2 then handover note for (c)
13:50 B0 full C snapshot (6 families move; rest bit-exact) -> parent for maintainer
13:53 #1732 head 354ce34 clean (split applied) -> parent
13:57 filed #1733 (kijima-ii alpha LR nan regression since 53155fc) -> B0 bisect; B5 strict xfail; parent informed
13:59 #1732 MERGED 9951a8f; #1635 closed
14:00 B6b doing pci/shared-cov tests; spawned #1710 session session_01L6RpnZZ4XiG6EA5BshTMGs (handover in prompt)
14:01 B4 PR #1734 (c1 degradation) d7ef617 clean -> parent
14:01 B7 #1684 split rule breaks principle 6 at origin; rec origin-moved params in (a) -> parent (+ shape coef sub-question)
14:03 B6b PR #1735 (tests pci/shared) f7fb715 clean -> parent; B6b stopped
14:04 #1734 MERGED 47ac1f7; M&E section confirm on maintainer list
14:05 #1735 MERGED b395b64. parent #1731: origin-moved params with separation (a); relayed B7
14:09 B8b PR #1736 (PR1) d0ec062 clean -> parent; handover for (c) saved briefs/b8c_handover.txt; PR2 queued
14:10 spawned Bounds 8c session_01L6RpnYzkLs7uF9CZmyc3ih for #1637 (c): JointModel design first, refusal audit after PR2
14:11 B8 sent 4 PRs; #1718/#1737 still DeprecationWarning, #1737 rmst (A) wrong, all 3 conflict w/ dev -> told again (full list)
14:11 B8 read all, doing #1718 FW, #1721 merge, #1737 FW + option C
14:12 #1710: expm accurate (mpmath 50 digits); 33.32 is stale-grid artefact; boundary rule (neg_ll at hazard 0 <= fit) approved; stale grid -> own issue
14:13 B8c JointModel design approved (fixed nodes, param_cb, bca; edge params refuse not nan)
14:24 B5 PR #1738 (part b) 9a0cab6 clean (conflicts w/ #1736 changelog/DECISIONS) -> parent; B5 part c
14:24 HOURLY: nudged B4 (c2), B7 (#1731 origin rule). B5 part c; B6b done; B8 fixing 3 PRs; B8b PR2 queue; B8c JointModel; #1710 session tests; B0 #1733 + #1690 waiting. dev b395b64
14:25 B5 part c plan approved (c1, c2); B7 #1731 origin rule built, queue ~45 min; B4 c2 started
14:27 #1733 cause: VirtualAge overflow -> likelihood overstated; fix approved separate PR. Disconnected LR set question -> parent
14:27 parent: disconnected LR = (a) documented; filed #1739; B0 to fold docs + DECISIONS into #1733 PR
14:31 B0 PR #1740 (closes #1733) 8653b5a clean -> parent; suggested order 1740, 1736, 1738
14:32 #1740 MERGED e893d6b; #1733 closed. #1736 on hold (1 options failure, parent rerunning); B5 to merge dev + xfail->plain on #1738
14:38 filed #1741 (stale-grid clip at 700) for #1710 session
14:42 B8 #1718 128fca0 / #1721 4c72b30 FutureWarning ok, but conflict DECISIONS w/ dev e893d6b -> merge again; #1737 option C done, run going
- 14:43 B8b: #1736 merged dev e893d6b locally (98ea0c4, unpushed); not-slow -k passes 74; running 941-case slow -k to name the failure
- 14:45 B5 c1: PI/CS-NHPP/CS-PI LR+boot+BCa on bounds/5c-recurrent-regression b7dd9f2 (built on #1738); LR Z-row pairing bug found+fixed w/ closed-form test; queue+review running, PR to follow; then c2
- 14:48 B5 c2 decision: theta free on [0,inf) in LR region at boundary (was held -> nan); approved per #1633 b2 row + Self&Liang; chi-bar edge; JF alpha per #1690 strict xfail; DECISIONS row + changelog. Flag to parent with PR.
- 14:52 B8c: JointModel part1 local 2e7b612; LR ends match indep profile 1e-4; node re-placement same deviance; 0/200 refits left out x3; suites+conformance -k Joint+review running; PR after
- 14:53 B4 c2 PR #1742 ab8f19d spot-checked OK (dev contained, no junk, only DECISIONS/changelog append conflicts w/ others) -> sent to parent; close #1633 by hand after merge. B4 -> #1726. NOTE: multi-ref fetch makes FETCH_HEAD=first ref; fetch PR alone.
- 14:55 #1736 pushed 98ea0c46a4d; full options -k 941 pass; spot-check OK -> parent (asked for failing case name if recurs). B8b -> PR2.
- 14:55 #1742 merged (dev 6e4b8ab). Closed #1633 by hand. Parent: #1736 options failure was load-dependent (941 pass); needs dev merge again. Rule: children merge dev just before send; forward heads in sequence. Told B8b,B8,B5,B7.
- 14:58 B7 #1731 018407a: origin rule done; conflicts w/ dev 6e4b8ab DECISIONS only -> asked re-merge. Note for parent: all 75 calib groups re-run; 2Z-1 case checks open end (2e-6 optimiser diff vs rtol 1e-6), documented.
- 14:59 DEV RED: test_every_reference_file_is_present (r_multistate_reset_cox from #1603, r_multistate_panel_profile from #1732 unregistered). Fix branch fix/register-multistate-reference-files 1f6946c pushed; asked parent whether to open PR. B8b PR2 #1743 de7864e open (stacked on #1736); B8b stopped. Maintainer items from #1743: CoxPH refit tol default, pre-entry times not missing, D&H section, proposed DECISIONS rows.
- 15:00 Opened PR #1744 (ref-file fix, parent asked). #1736 new head ac8eb3e spot-checked OK -> parent, order #1744 then #1736. Parent adds test_reference_files to pre-merge set for PRs adding ref JSON.
- 15:00 #1731 ce77fea spot-check OK -> parent (3rd after #1744,#1736); will conflict w/ #1736 DECISIONS -> B7 re-merges after.
- 15:01 Merged #1744 (dev 0d74fa5) and #1736 (dev 4cac071). Asked B8b re-merge #1743, B7 re-merge #1731.
- 15:01 Parent: #1731 2Z-1 must check finite end vs tolerance derived from OPTIMUM_GTOL x2 coding factor (as derivation). Relayed to B7; report numbers if doesn't fit.
- 15:04 #1743 5da1c57 spot-check OK -> parent; conflicts w/ #1731 DECISIONS only.
- 15:05 #1743 tests 162 pass; options conformance running at parent. Filed #1745 (pre-entry missing, stored tol, penalised/TV CoxPH bootstrap, D&H 5.3.1). Assign to first free child.
- 15:05 #1743 merged; dev c05f7072. Next #1731 after B7 re-merge.
- 15:06 #1710 session: review fixes done, dev merged, re-running; 8/12 refits flag h->d run-off on _markov_visits(20,7). Asked: kept-at-0 or left-out, behaviour, rate on 300-unit fixture.
- 15:06 #1710: flagged refits kept at 0 (boundary estimate, #1683 rule), counted in warning; numbers (20-unit cb/param_cb, 300-unit flagged share) going into PR body.
- 15:10 #1731 ee96ab8 merged dev c05f707 but lacks parent's 2Z-1 finite-end check; held; sent back to B7.
- 15:11 #1738 e5638a1 spot-check OK -> parent (ahead of #1731 which is held).
- 15:16 #1738 merged -> dev 1d54456; closes nothing (#1634 open). Told B5 (merge dev into c1, open PR) and B7 (merge 1d54456 after 2Z-1).
- 15:16 B8 sent #1718 a965af8, #1721 b4a2c74, #1737 14c20cd (on c05f707); dev now 1d54456 -> all conflict DECISIONS/changelog. Asked serial: #1718 now, then #1737, then #1721.
- 15:20 #1718 e86e1c4 spot-check OK -> parent.
- 15:20 B8c decision: JointModel edge-held fit -> prefer free edge param via #1703 engine (as B5 theta); else refuse lr for all params + gap issue + DECISIONS. Review fixes ok.
- 15:20 #1731 2146e67 with derived tol (3.6e-3 vs obs 1.1e-6) -> parent, suggested #1718 first; flagged looseness. B5: no xfail for JF alpha (D=0 exactly) accepted.
- 15:21 B7 confirms 2146e67 covers both requests; dev still 1d54456. Waiting on parent.
- 15:22 #1721 8a0fec8 spot-check OK -> parent. Parent holds #1718,#1731,#1721 (mutually DECISIONS-conflicting).
- 15:24 HOURLY: B8, B8c running; B5 working; B7 waiting; B8b done. Nudged B4 (#1726 then #1745), B0 (#1716 then #1569), #1710 session (PR). Trigger prompt updated.
- 15:25 #1737 6c21e97 (contains #1718 e86e1c4 + dev) spot-check OK -> parent, after #1718.
- 15:25 B8c: edge-held fallback (refuse lr all) shipped; filed gap #1746. B8: all 3 heads already on 1d54456; will refresh #1737/#1721 after #1718 merge.
- 15:30 Parent order: #1718, #1737, #1731, #1721. #1731 2Z-1 tol accepted as is. Awaiting B8's NP -k for parent.
- 15:30 NP -k relayed to parent: -m 'not slow' -k 'KaplanMeier or NelsonAalen or FlemingHarrington or Turnbull'.
- 15:35 B0 PR #1747 (closes #1716) 38c0239 OK but CODE conflict w/ #1731 in parametric/_bootstrap.py -> queued after #1731; B0 re-merges then. B0 -> #1569. Close #1716 by hand after merge.
- 15:35 #1710: full 20-unit fit is boundary; Wald collapses lower=upper=est (told: should be nan; if pre-existing file issue), LR nan (gap; compare dev). ETA PR 30-45m. B4 #1726: coef LR for CoxFrailty/CoxME on bounds/4d-cox-coef-lr 35f6ce7, matches R to 1e-6/1e-8; tests+review running.
- 15:35 B5 c1 PR #1748 2f39c34 spot-check OK, clean vs all queued -> parent. B5 -> c2.
- 15:40 #1710: Wald collapse was introduced (se nan) -> fixed to nan + test; LR raised on dev, now nan + warning; LR [0,inf) region -> new issue (awaiting body). 300-unit main fit verified.
- 15:40 Filed #1749 (multistate LR edge at hazard 0), follow-up to #1635. Unassigned.
- 15:46 B0 ack #1747 plan; #1569 started (snapshot 4 cases -> extending to 16 per 4 Dec verdict).
- 15:50 #1718 merged -> dev 42e1abfe. Parent testing #1737; queue #1737,#1748,#1731,#1721,#1747. B7 asked re-merge. Filed #1750 (bootstrap warning names cause). Unassigned: #1745,#1746,#1749,#1750,#1695,#1739,#1741.
- 15:52 #1731 7bd6498 (dev 42e1abf) OK, clean vs #1737/#1748 -> parent.
- 15:53 #1737 merged -> dev 06ae88bf. Parent testing #1748, then #1731. B8 to re-merge #1721 after #1731 lands.
- 15:59 #1748 merged -> dev 365cca7c (1540/42 conformance). Parent running long suite on #1731.
- 16:11 B4 PR #1751 (closes #1726) d896f9e spot-check OK -> parent. B4 -> #1745. Close #1726 by hand after merge.
- 16:12 Parent: sup reference accepted (decided by principles); order #1731 -> #1751 -> #1721 -> #1747. B4 told.
- 16:13 B4 #1745: past-half refusal exists only in #1731 (#1684) -> told B4 implement per parent, reuse helper. Asked parent whether to apply past-half across all bootstraps (engine issue).
- 16:14 Parent: past-half everywhere in engine. Filed #1752 -> B7 after #1731 merges.
- 16:17 #1751 b848448 (DECISIONS decided). B4 #1745: nan per time + warning OK; no predicate factoring (left to #1752).
- 16:21 B4 #1745 built 7f7fb25 (items 1-4), review running. Reminded: no predicate swap; flag D&H 5.3.1 unverified.
- 16:24 HOURLY: B4 running (#1745); B0 snapshots running; B5 c2; B7/B8 wait on #1731. Nudged #1710 session & B8c. Trigger updated.
- 16:25 B8c: JointModel branch bf927a4 on dev 365cca7; final checks ~35m; fixed test_options._parameters JointModel branch (40 harness failures).
- 16:25 #1710: 20-unit n_boot=12 bootstrap cb [0.0497,0.1679],[0.1534,0.3997], 8/12 at limit; n_boot=200 stopped; 300-unit now 40 refits. PR ETA ~17:15.
- 16:28 MAINTAINER #1690 decision (2 steps) -> B0 (ahead of #1569); comment posted on #1690.
- 16:43 B5 c2 PR #1753 adb6c9c OK (clean vs #1731/#1751) -> parent. Filed #1754 (JF from_params Wald, MODULES) -> B5.
- 16:44 #1753 HOLD: B5 found it introduced JF from_params AttributeError; fix going onto #1753. #1754 narrowed to MODULES.
- 17:02 DEV RED (365cca7): NelsonAalen rmst/mean_cb refusal (bisect 8cf1d258, #1649/#1728) -> B8 fix PR; CoxFrailty test_662 + every-spelling x3 (+pickle) cleared by #1751 (verified). Told parent. #1755 (B4) to spot-check.
- 17:02 #1731 merged -> dev 98a04f0. Told B4 (#1751 re-merge, then #1755), B0 (#1747 resolve _bootstrap.py), B7 -> #1752. #1755 a3bd846 ok but needs dev merge.
- 17:03 Filed #1757 (dev red stale expectations) -> B8c (before audit). #1756 (B8c JointModel) ok but needs DECISIONS re-merge onto 98a04f0. B0 #1690 step1: LogNormal[offset] exception + wall rule A + NB -> asked parent. Parent: full univariate+recurrent suites pre-merge for shared code.
- 17:03 B7 started #1752 from dev 98a04f0.
- 17:03 Parent ruled #1690 step1: (a) LogNormal[offset] moves allowed, (b) wall rule A + warning naming fixed gamma, (c) NB declared. Relayed to B0.
- 17:04 B0 #1690: approved option (2) walk-first, limit decides uncrossed side; Frechet 99% noise root left for step 2. Told parent.
- 17:04 Parent agrees walk-first; GeneralizedF to follow same order, list any moves. Relayed to B0.
- 17:05 #1758 (#1710) 32306e3 ok but new flake8 E203 parametric_panel.py:302 -> asked fix. Added warning case to #1750. Note: dev has pre-existing E203 in multistate/_bounds.py:62, _joint.py:119.
- 17:06 Retracted E203 (pyproject ignores). #1758 32306e3 -> parent. NOTE: lint with repo config (flake8-pyproject); plain flake8 misreads.
- 17:06 #1758 now a6bb596 -> parent. #1753 unheld 47f0937 (fix) -> parent. B5 opening #1754 PR.
- 17:07 #1759 (closes #1754) 2ec700c -> parent. B5 -> #1749 (after #1758 lands). Close #1754 after merge.
- 17:07 #1759 merged -> dev 685f8a8; closed #1754. Parent testing #1758 then #1753.
- 17:09 B5 #1749: approved (a) finite-edge families via engine edge; (b) infinite-limit families refuse lr -> bootstrap, issue to file. Starts after #1758.
- 17:09 Filed #1760 (multistate LR infinite-limit families).
- 17:11 B7 #1752: past_half in engine; told: no seed-picking, inject resample indices; nan+warn instead of raise (flagged parent); justify QuantileRegression/lowess exclusion.
- 17:11 Parent accepts #1752 nan+warn (names values w/ counts, alternatives, one warning class; changelog+DECISIONS). Relayed to B7.
- 17:14 #1756 3c92cca (dev 98a04f0, mt clean vs 685f8a8) -> parent. B8c #1757 fixed locally, full suites running (~1h).
- 17:16 B7 #1752: script_resamples helper (no seed picking); QuantileRegression included; lowess excluded with reason; changelog done; targeted runs in progress.
- 17:18 B8 PR #1761 (NA refusal wording) ef0626f conflicts changelog w/ 685f8a8 -> re-merge asked. #1721 after #1761.
- 17:21 #1761 d152a8e (dev 685f8a8 contained, no junk) -> parent.
- 17:24 HOURLY: dev 685f8a8. Nudged B4 (#1751 re-merge), B0 (#1747 re-merge + #1690 status). B7 running #1752; B8c running suites. Trigger updated.
- 17:25 #1751 7e3643c (dev 685f8a8) -> parent. #1755 after #1751.
- 17:26 #1758 HOLD: test_the_others_not_definite_are_said_as_well fails on parent's build (np 2.4.6/scipy 1.17.1); asked #1710 session for eigenvalues + build-independent fixture.
- 17:29 #1751 post-merge green (68; conformance 514). Relayed.
- 17:30 #1758 10946a7 (build-independent test; dev 685f8a8) -> parent.
- 17:30 #1747 f731ab1 (dev 685f8a8, _bootstrap.py resolved) -> parent. B0 back to #1690 step1.
- 17:30 B7 #1752: warning conditions in; DECISIONS/changelog done; 2 test_exact_intervals fails are pre-existing (#1757); queue 76%.
- 17:34 B0 #1690: Gamma[offset] beta lower 80% = 0.1951 (first crossing after re-walk), wall rule kept + constructed test. Told parent.
- 17:34 Parent: check nesting of Gamma[offset] beta lower 80% between 95% and 50%; relayed to B0.
- 17:36 #1761 merged -> dev 4e3808b8. B8 asked #1721 re-merge. Parent testing #1751, then #1758.
- 17:40 B0 #1690: LogNormal[offset] 1e-10 hits wall first -> mu lower -inf (as dev) + warning, sigma upper nan->inf + warning; no exception needed. Relayed to parent.
- 17:41 #1721 6c63406 (dev 4e3808b8) spot-check OK -> parent.
- 17:43 #1752: past-half extended to CR rmtl & KM/NA rmst/mean_cb bootstraps (ruled; told parent).
- 17:43 Parent agrees past-half for RMST/RMTL (under option C; note to maintainer).
- 17:46 B0 #1690 step1: nesting OK (test added), wall rule tested 3 ways, code done; 62-case snapshot running (hours). Relayed.
- 17:48 B7 #1752 at 8024a36 local: rmst/mean_cb/rmtl past-half done, review fixes in; targeted re-run ~1.5h.
- 18:22 B8c PR #1762 (#1757) dce7f52: conflicts w/ #1751 in test_summary.py -> asked to drop that edit. Then refusal audit.
- 18:23 #1762 cbdf60e (5 test files, clean vs #1751) -> parent. Close #1757 after merge.
- 18:24 B8c audit list done (citations missing x7, 2 wrong reasons, QR wald generic; D&H 5.2.2 x25 unverified). Waits #1751. Told: don't mass-change D&H; flag for maintainer.
- 18:24 HOURLY: dev 4e3808b (parent testing #1751 since ~17:36). Assigned: B8 -> #1695; #1710 session -> #1741 (after #1758); B4 -> #1746 (after #1755). Unassigned: #1739, #1750 (after #1752), #1760.
- 18:25 #1741 plan approved (drop 700 clip; expm vs mpmath at large norms; list moved fits). Starts after #1758.
- 18:26 B4 #1746 plan approved (mixed nodes: embedded adaptive + prior GH in edge dims), plus check vs fully re-placed/more nodes at LR ends. After #1755 and #1756.
- 18:26 #1741: expm accurate to 1e38, nan >=1e40; cap 1e30 approved + test expm finite at cap.
- 18:28 B8 #1695: approved lean integrand + scipy quad for few points (~4x), pin test 1e-12, fallback tests.
- 18:39 B7 PR #1763 (closes #1752) b2d0d4e -> parent. Conflicts #1755 test file (B4 resolves). Close #1752 after merge. B7 free.
- 18:40 B7 #1750 plan approved (causes count, describe_left_out, kept at limit; panel advice after #1758). Starts after #1763.
- 18:44 B0 #1690: LV/GenF regressions fixed; band start rule (1) approved for offset-LogNormal sf band.
- 18:51 B8 PR #1764 (#1695 speed, 4.3x) 5915fa8 open; review running; final head to follow.
- 18:58 B0 #1690: option(1) built (offset-LogNormal band = dev). NB band: approved (A) private shifted-Poisson LimitFit.
- 18:58 #1751 merged (3512107), #1762 merged (a8273b7). Closed #1726, #1757. Queue: #1753 testing, then 1758,1747,1763,1756,1721,1755 (re-merges needed).
- 18:59 Opened PR #1765 (.gitattributes union) 2adaa90 -> parent. Asked #1710 session re-merge #1758, B0 re-merge #1747.
- 19:01 #1765 merged -> dev 781ec59. #1758 505d6d4 (mt clean) -> parent.
- 19:09 #1747 d1d14a0 (dev 781ec59) -> parent. #1690 NB band exact via _ShiftedPoisson (1.4e-13 from brute force).
- 19:12 #1764 4ffb3a7 (bit-identical, 2x) -> parent. Filed #1766 (cif collapse) -> B8.
- 19:24 HOURLY: dev 781ec59; parent testing #1753. Asked re-merges: B7 #1763, B8c #1756 (+ start audit), B8 #1721, B4 #1755. #1758,#1747,#1764 ready.
- 19:27 #1755 d911eae (dev 781ec59) spot-check OK -> parent.
- 19:27 #1763 923082f (dev 781ec59) -> parent.
- 19:34 #1756 d1d6c27 (dev 781ec59) OK -> parent. B8c started audit.
- 19:40 #1721 67a9edb (dev 781ec59) OK -> parent. B8 #1766 fix built (<=4.4e-14 vs mpmath), review running.
- 20:02 B8 #1766: log-p CIF integral, <=2e-12 vs mpmath on 11 cases; asked before/after table + unchanged tolerances; rebase after #1764.
- 20:04 #1753 merged -> dev 89da320. Parent testing #1758.
- 20:24 HOURLY: dev 89da320; all 7 queued heads mt-clean. Children waiting on merges; B8c audit, B0 #1690 running. Trigger updated.
- 20:30 #1758 merged -> dev 2e79d61; closed #1710. B5 -> #1749, #1710 session -> #1741 started. Parent stack-testing #1747,#1763,#1756,#1721,#1764. B4 #1755 re-merge after #1763 (+ past_half).
- 20:30 #1710 session started #1741 on fix/forward-stiff-cap; logging which tests hit the 700 clip first.
- 20:31 B5 #1749 dd1c696: LR ends match brute-force closed-space (3.8414588); Weibull refuses -> bootstrap; no param_cb so chi-bar n/a. Queue+review running.
- 20:45 B8c PR #1767 (refusal audit) a851d00 -> parent. Asked MSPH reset gap issue body.
- 20:46 Filed #1768 (MSPH reset Wald, Spitoni 2012; check full text first). B8c to cite in #1767 DECISIONS.
- 20:46 #1767 head 7a35df3 (cites #1768) -> parent. B8c done.
- 21:05 B8 #1766 b2e54b8 local: zero-inflated fix, table vs dev <=4e-14 CIF; 2nd review; re-time after #1764 merge.
- 21:14 #1769 (closes #1741) 21eb63c -> parent. #1710 session done after merge.
- 21:25 HOURLY: dev 2e79d61; parent stack-testing 5 PRs (~1h). All children waiting/working; none to nudge. Trigger updated.
- 21:41 B5 PR #1770 (closes #1749) 01303de -> parent. B5 free (#1687 flip after #1690; #1760 candidate).
- 21:42 B5 #1760 plan approved (zero scale lambda for Exp/Gompertz/Weibull + PH/AFT/PO baselines; ODE reference). After #1770.
- 21:59 #1690 step1 d6859e3 (branch; refs/pull lagging) -> parent; asked B0 explain ExpoWeibull 1.1e-4 band moves; B0 -> step 2.
- 21:59 Parent: GitHub ignores union; stack green (13548 + 3994). Sequential re-merge: #1747 (asked B0) -> #1763 -> #1756 -> #1721 -> #1764; then #1755. Use mergeable_state, not my merge-tree. Parent testing #1769+#1770, #1767.
- 22:00 Parent reviewed #1690 step1: accepted except 4 ExpoWeibull band moves need direct solves. Relayed. Merge order after 5 re-merges: #1767, #1769, #1770, #1690.
- 22:24 #1747 still dirty (B0 hadn't re-merged) -> urgent ping. #1690 ExpoWeibull bands: pre-existing Frechet nll-only limit; proposed Frechet LimitFit PR; asked parent.
- 22:24 HOURLY: filed #1771 (band call-order + Frechet LimitFit) -> B8c. #1690 step1 accepted w/ shortfall. Stack waiting on B0 #1747 re-merge (pinged).
- 22:25 #1747 re-merged dcd3ae3, GitHub clean -> parent. Next B7 #1763 after it lands.
- 22:25 B0 #1690 step2: needs mpmath runtime dep -> asked parent (rule or maintainer).
- 22:25 #1747 merged; closed #1716. B7 re-merge #1763 asked.
- 22:26 #1763 re-merged e308e00 (dev 3e4748f) -> parent.
- 22:27 #1763 merged; closed #1752. Asked B8c re-merge #1756, B4 re-merge #1755, B7 start #1750, B0 code step2 assuming mpmath dep (maintainer asked).
- 22:27 #1756 re-merged c97d299 (clean) -> parent.
- 22:28 #1756 merged. B8 re-merge #1721 asked; B4 #1746 unblocked.
- 22:28 #1721 re-merged be40c32 (clean) -> parent. B8 #1766: more near-top fixes, LR 18.5s vs dev 17.35 (slower; ask after #1764).
- 22:28 B0 step2 prototype OK (ExpoWeibull beta lower spurious root rejected, mu 5.07e13 kept); told proceed w/ hard dep.
- 22:29 #1721 merged. B8 re-merge #1764 asked.
- 22:29 #1764 re-merged 9ac4e28 (clean) -> parent.
- 22:30 #1764 merged -> dev 2b02db9; stack complete; closed #1695. Asked re-merges: #1767 (B8c), #1769 (#1710 sess), #1770 (B5); B8 #1766 merge+PR. #1755 pending B4.
- 22:30 dev after #1764 is 19cec1e (correction).
- 22:30 #1769 re-merged 6754f3c (clean) -> parent.
- 22:32 #1770 re-merged e1f1b01 (clean) -> parent. B7 #1750 7b4488a local, review running.
- 22:33 #1755 2ab0995 (clean; past_half engine) -> parent. B4 -> #1746.
- 22:38 B8c #1771(b): can't reproduce large order dependence; only hints (<=1.7e-14). Plan approved (drop hints). Asked B0 for exact repro call.
- 22:39 #1767 f1c4082 (clean, dev contained) -> parent. 1767/1769/1770/1755 all clean & with parent.
- 22:39 Parent stack-testing 1769,1770,1767,1755,1690 on 19cec1e (~1.5h). Heads frozen; told children. #1690 re-merge after #1755.
- 22:47 #1690 ExpoWeibull 4 bands: doubles can't settle; pending step2/#1771a. Relayed. Re-asked B0 for call-order repro.
- 22:56 B0 step2 built (bounds/1690-root-check). IG frailty gap: told unchecked far roots -> open+warning (not doubles), follow-up issue.
- 22:58 B8 #1766 merged dev; LR 10.88s vs dev 7.95 (+37%); 0/150 random flagged (dev 27/50); 3rd review running; PR after.
- 23:13 Filed #1772 (JointModel fixed nodes wrong near sd 0; dev bug from #1756). Approved B4 option A (fully adaptive). Told parent.
- 23:13 Parent agrees #1772 option A; release-guard note on #1772; B4 flag >1e-4 moves.
- 23:19 B0 retracted call-order claim (two trees). B8c close #1771b on hints. #1690 snapshot before-side tree unclear -> re-record on exact dev after re-merge; told parent hold merge until re-listed.
- 23:19 B0 step2 pushed 3c3143c on bounds/1690-root-check (PR after step1). Resent IG frailty answer; asked reason for 2.2e-6 band move.
- 23:20 B0: #1690 before-snapshot 57/61 on 365cca7, 4 (ExpoWeibull, Exp[offset], JointFrailty, WeibullAH) on 1d54456; will re-record on exact dev after re-merge. IG scan running; unchecked far root = open default.
- 23:24 IG frailty gap moot (108 roots none far). Filed #1773 (IG frailty mp likelihood). Step2 default: unchecked far root -> edge/open+warning; 61-case snapshot running ~2.5h.
- 23:24 HOURLY: dev 19cec1e; 5 PRs in parent stack test (clean); all children working. Trigger updated.
- 23:34 #1690 step1 REGRESSION: test_609 probe count 8 vs 4 (passes on dev). Told parent+B0 (fix with re-merge). B8c #1771 (a)+(b) built; Frechet LimitFit.
- 23:34 B0 test_609 cause found (option(1) drops limit points -> probe both slices); fix local, push with re-merge.
- 23:37 B0 test_609 fix verified (140 passed); held until post-#1755 re-merge.
- 23:53 B7 PR #1774 (closes #1750) 87b8500 clean -> parent. Dev red: test_sensitivity since 2fe25ee (#1630) -> B7 fix.
- 23:59 Parent stack: 17112 passed, 2 fails from #1690 (test_609 + JointFrailty flat-profile timeout 389s vs 60s). Sent #2 to B0 (find cause, propose fix within ruling). Other 4 green; conformance running.
- 00:00 Parent: #1774 queued after the four; adds test_planning to full-suite runs.
- 00:13 #1769 merged -> dev 03a08a3; closed #1741. B5 re-merge #1770 asked. B0 decisions (rule(1) refine; combine step1+2) -> parent.
- 00:14 #1770 re-merged 6f51f45 clean -> parent. B5 #1760 early warning: Weibull zero scale LOS too narrow (beta unreachable at lambda=0).
- 00:21 B4 #1746/#1772 option A built (5b29d53); filed #1775 (speed). Told parent.
- 00:21 #1770 merged; closed #1749. B8c re-merge #1767 asked. Parent: rule(1) refine OK; combined PR -> maintainer; #1760 Weibull refuse unless sound search.
- 00:23Z #1767 head 5e23dd05 spot-checked (dev contained, clean, no cache, no DepWarn); forwarded to parent. Next: B4 re-merges #1755 after #1767 lands.
- 00:23Z #1767 merged (5e23dd0). It is part of #1637 and closes nothing. Asked B4 to re-merge #1755. Queue: #1755, #1774 (full suites + test_planning), #1772.
- 00:24Z Hourly check: no failed children. B0 running; B4, B5, B7, B8 and B8c idle and review_ready. dev is 9406595. Trigger prompt updated.
- 00:25Z #1755 head dce370be spot-checked (dev 9406595 contained, clean, no cache/DepWarn/JSON). B4 reports 164 passed. Forwarded to parent.
- 00:26Z #1755 merged (dce370b); #1745 closed by hand. Asked B7 to re-merge #1774 and B0 to re-merge #1690, add its fixes and re-record the snapshot (#1690 stays held).
- 00:26Z B0 asked: the far stop needs step 2. Decided (a): #1690 = dev + test_609 fix + snapshot, JointFrailty test left red and explained; the combined work on bounds/1690-combined (no PR). Told the parent.
- 00:27Z #1690 head 58ed6a45 (dev 75e96599 = after #1755; clean). The JointFrailty time limit is red as expected. The before snapshot is recording (~2.5 h), then the after snapshot. Combined branch 7ee4af13 is local, to be pushed with no PR. Held.
- 00:35Z Combined branch: 846 passed, 3 failed in test_profile_bounds. Ruled: (1) walked-parameter-only far rule for non-mp models, OK if recorded in DECISIONS and flagged in the PR as a refinement of rule (1); (2) end solve cached per side, OK; (3) give the test region an exact mp_neg_ll plus a sibling expecting open with a warning, OK. JointFrailty now 39 s.
- 00:43Z #1774 head 787a3c0e spot-checked (dev 75e9659 contained, clean, no cache/DepWarn/JSON; issue numbers only in docs/tests). One merge conflict kept both sides; refit_advice now names lr for an Exponential run-off. Forwarded to parent for full suites. B7's sensitivity fix (5e51561) is in review.
- 00:47Z #1776 (B7 sensitivity: refuse the case bootstrap; fixes the dev red) head 83f1121d spot-checked (clean; shares only DECISIONS/changelog with #1774, pair clean). Forwarded; it queues after #1774 and needs a re-merge then.
- 00:51Z B8 #1766: the 3rd review found slivers from level-crossing cuts (cure cliff 3.8e-5, Poisson 4.5e-6). Replaced with a fixed design: linear-p above F/64, log-p pieces ≤36 below, and a geometric mesh graded to the top and known kinks. Review cases ≤3e-12; LR 8.10 s vs dev 7.95 s before grading. Full recheck running, then the PR.
- 00:53Z B0: #1690 58ed6a45 (JointFrailty test red, expected); combined 0de42f0f pushed with no PR (850 passed; JointFrailty 49.7 s loaded / 39 s alone vs 60; mpmath is a runtime dep there). Spot-checked; told parent. Snapshots pending.
- 00:53Z Parent: add a profile-solve count assertion to the JointFrailty test on the combined branch (60 s limit unchanged). Relayed to B0.
- 00:57Z B4 #1746/#1772: review fixes committed at d6fa4ee (spread ≤1e-9·|mean| is the edge; a corr edge needs PSD, else inf). Joint, slow edge, conformance, lint and mypy re-running, then the PR.
- 00:57Z Combined 7b6e37bc: the JointFrailty solve count {-1:40,1:40} is asserted and stable; but 57 s per run vs the 60 s limit (loaded box). Told the parent.
- 00:57Z Correction: the combined head is 5a0ac692 (verified: 0de42f0f + test_joint_frailty.py). Parent told.
- 01:25Z Hourly check: dev is 75e96599; #1774, #1776 and #1690 all open and clean. No failed children. B0 idle/disconnected; asked whether the before snapshot survived. Trigger prompt updated.
- 01:25Z B0: the before snapshot died in a container restart at 50/61; resumed on the same 75e96599 with the same settings, 11 left (JointFrailty ~1.8 h). Branches intact.
- 01:26Z B5 #1760: no sound search (Weibull D 3.643 < 3.841; Gompertz 3.127); keep #1770's refusals. Ruled: a small PR (DECISIONS row + Gompertz refusal test) after #1776; evidence to be commented on #1760; wip/1760 dropped. Parent told.
- 01:28Z #1777 (B5, #1760 DECISIONS + Gompertz test) head 583d2e09 spot-checked (clean, 2 files). Forwarded; it queues after #1776 and needs a re-merge then. Close #1760 on landing.
- 01:32Z #1777 merged (583d2e0) ahead of the queue; #1760 closed by hand. Asked B7 to re-merge #1774 for DECISIONS only (code tree unchanged so the parent's full run on 787a3c0 stands).
- 01:32Z B8c #1771: the snapshot was killed twice by restarts and resumed (baseline 80/81). Branch pushed at 7cdb1fec with no PR. The after-snapshot is running; timing will come from a separate controlled benchmark. Note: #1771 waits for #1690 to land anyway.
- 01:34Z #1774 re-merged to 51da5c14 (dev 4238cab); vs 787a3c0 only DECISIONS and #1777's test (identical to dev) differ; PR diff unchanged. Forwarded.
- 01:51Z #1778 (B4, closes #1746 and #1772) head bf505131 spot-checked (dev 4238cab contained, clean, no cache/DepWarn/JSON; overlaps #1774/#1776 only in DECISIONS/changelog). Forwarded; it queues after #1776. LR 4-6x slower -> #1775 (maintainer).
- 01:52Z Parent: the #1774 run continues; then #1776 after its re-merge, then #1778 (full joint + conformance -k Joint) after its re-merge. The slowdown and DECISIONS rows go to the maintainer with the merge report.
- 02:06Z B8 #1766: recheck done (review cases ≤1e-11; sweeps 0 flagged vs dev's 27/25; 61 tests pass). LR cb 13.3 s vs dev 7.9 s (graded mesh kept; speed follow-up). Head 478190ce local; targeted suite, fixture table and independent review running, then the PR.
- 02:09Z B0: restarts every ~40 min; before 60/61, after 33/61; JointFrailty (1.8 h) can't finish. Ruled: (b) report 60 cases now, JointFrailty pending, with an exact run recipe; asked the parent whether it can run the two JointFrailty parts.
- 02:09Z The parent will run the JointFrailty parts (75e96599 and 58ed6a45) after #1774. Relayed B0's recipe (flags verified at both commits). Output part file: lr--JointFrailty-86e12a6c.json, to go to B0.
- 02:24Z Hourly check: dev is 4238cab; #1774 at 51da5c14 is still under the parent's run; no failed children. Trigger prompt updated.
- 02:46Z #1774 merged (dev f6d33d16; parent: 16905 passed, 1 failed = the pre-existing test_sensitivity that #1776 fixes). #1750 closed by hand. B7 asked to re-merge #1776. The parent is running both JointFrailty parts (~2 h) and will send them to B0.
- 02:50Z B8 #1766: the 4th review found regressions from the graded design (cure cliff 1.3e-3, f0+gamma 2e-4, Geometric overflow, discrete 7.7e-5, 6x slower). Ruled: narrow to the collapse only; no case worse than dev (table over all review cases + sweeps); fix the overflow; file a separate issue for near-top accuracy; report timing.
- 02:57Z B8 #1766 narrowed: the collapse is fixed; 2 cases worse than dev (steep Gumbel 3.5e-8 vs 3e-16; zero-inflated kink 4.5e-7 vs 1.1e-7). Ruled: try a per-piece error target for [F/64,F]; if it doesn't clear them (or costs >20%), accept and document as 'worse than dev' in the PR and the follow-up issue.
- 03:03Z B0: the #1690 snapshot found a step-1 regression (LogNormal[offset] qf(0.95) 99% lower 17.707152 vs the root 17.700278) caused by the _lr_keep_points filter. Approved: remove the filter, keep the walk-on skip, drop the one structural assertion. The after side is to be re-recorded at the new head; asked whether JointFrailty touches the filter (the parent's after part may be stale). Warned B8c about #1771.
- 03:03Z B8c: #1771 doesn't touch _lr_keep_points, but ExpoWeibull's 2nd LimitFit is acted on by the filter. Plan: finish the snapshots; on #1690's new head, merge it and re-record the ExpoWeibull cases. TODO: send B8c the new #1690 head SHA.
- 03:04Z B8 #1766: 3rd worse-than-dev case (Geometric vs Weibull 3.5e-9 abs vs dev 9e-12). The per-point scale was restored; the overflow fixed with an eps² floor. Ruled: accept the 3 as documented; the new discrete test, red at its written tolerance, stays as written; the PR opens red and goes to the parent as 'needs a decision', not ready.
- 03:09Z B8 #1766: the per-subinterval target cleared steep Gumbel (2e-16) at no measurable cost. Open: zero-inflated vector 1.5e-11 vs 1e-14; Geometric 3.5e-9 vs 9e-12. B8 proposed a strict xfail for 2 failing tests; refused (not ours to quarantine). Asked whether the zero-inflated test exists and passes on dev (then it's a regression); the PR opens red, 'needs a decision'.
- 03:09Z B8: the zero-inflated test is new in #1766 (not on dev; dev fails it too in single calls). Both red tests are new and are the accepted cases; listed at the top of the PR. Waiting for the full table and head.
- 03:17Z #1690 new head 64ee481e (filter removed; qf back to the root); combined 3f8c9b18. #1690 is now dirty vs dev f6d33d16 (re-merge before it lands). JointFrailty never reaches the filter, so the parent's parts stay valid. After side re-recording 6+13 cases. Sent B8c the SHA; told the parent.
- 03:18Z The parent independently confirmed the JointFrailty after part at 58ed6a45 stands for 64ee481e; both parts running.
- 03:25Z Hourly check: dev is f6d33d16; B7 idle since 02:47 with the #1776 re-merge unpushed, nudged. #1690 dirty vs dev (held). Trigger prompt updated.
- 03:25Z B7: #1776's dev merge is committed locally (9cca3ab, clean); the re-run (test_planning full + others) is in progress; push to follow.
- 03:27Z #1776 head 9cca3ab9 spot-checked (dev f6d33d1 contained, clean); B7: 1646 passed + 74 doctests. Forwarded.
- 03:32Z B0: at 64ee481e the LogNormal[offset] regressions are gone (sf(9), ff, Hf, qf match before; the df warning is gone). New hf(13) 80% move of 1e-6 rel, D being checked. 4th restart; after side 47/61.
- 04:24Z Hourly check: dev is f6d33d16; #1776 is clean and still awaiting the parent (pinged); #1778 and #1690 dirty as expected. No failures. Trigger prompt updated.
- 04:25Z Parent: testing #1776 since 03:40 (~2 h on 2 cores); the JointFrailty parts have been running since ~02:30.
- 04:30Z B8c #1771: merged 64ee481e (939b4f8a) and review fixes e17b0c25, local; 134 passed; refs reproduced to 1e-11; no timing cost. WeibullAH qf 8.2886->8.1482 (unsettled). Asked: D at both values; push now; open a draft PR stating it depends on #1690.
- 04:41Z #1776 merged (dev 518988e8; 10484 passed, test_sensitivity red gone). No issue to close (a follow-up to #1630). B4 asked to re-merge #1778. JointFrailty before part done (6894 s); after part running; the parent will push both to claude/clever-einstein-8rueu3 under scratch/jf_parts/ for B0.
- 04:42Z B4: #1778 merged dev 518988e locally (66615ae, no conflicts); joint and edge tests re-running (~40 min). Asked to push now.
- 04:42Z #1778 pushed at 66615ae; tests pending.
- 04:46Z Parent: the JointFrailty after part (58ed6a45) was killed at its 2 h limit; the before part is done. The parent asked the maintainer about a detached run. I suggested pushing the before part now, and as an alternative recording the after part on the combined head (fast), marking step 1's as not recorded.
- 04:46Z The JointFrailty before part is pushed (claude/clever-einstein-8rueu3 f5727acd, scratch/jf_parts/before_75e96599/); B0 has the path. The after-side option is with the maintainer.
- 04:47Z B0: before side 61/61 (the parent's JF part installed); after side 59/60 (JF after pending the maintainer). hf(13) 80% lower move (D-crit -5e-11 vs -7e-6, within _LR_RESOLVED 1e-3) accepted as a band-resolution move, listed only.
- 04:50Z B0: #1690 full move list (60/61) in the PR body; forwarded a summary to the parent. JointFrailty after part with the maintainer.
- 05:25Z Hourly check: dev is 518988e8 (#1776 in). #1778 clean at 66615ae6, waiting on B4's test report. #1771 pushed at 939b4f8a. No failures. Trigger prompt updated.
- 05:26Z #1778 head 66615ae6 spot-checked (dev 518988e8 contained, clean); joint 577 passed + edge 12. Forwarded for the stack test.
- 05:27Z B8 #1766: _last_mass removed (it caused 2 sweep failures). Worse than dev: 4 cases (7.8e-10, 1e-9, 1.5e-11, 3.5e-9). Sweeps flag 37 vs dev 61. LR +9%. Approved a final try: qagp breakpoints at known support ends/f0; keep only if no new worse case and <=+20% time, else ship as documented.
- 05:42Z B8c: draft PR #1779 (#1771) at c7a20a4c, depends on #1690. WeibullAH 1e-10 qf(0.95) lower: the true boundary is 7.6717; the search returns 8.29 base / 8.15 branch / 8.69 unpinned BLAS (all inside the region). B8c to file a separate issue (flat-valley shortfall + BLAS dependence).
- 05:44Z Filed #1780 (WeibullAH flat-valley shortfall + BLAS dependence) for B8c, whose session was denied the POST. Told B8c to cite it in #1779; told the parent (maintainer question).
- 05:44Z #1779 cites #1780. The parent ruled on #1780: search harder (pin the 7.6717 value; same at 1 and several BLAS threads; a DECISIONS row with the fix); not a blocker; after #1690/#1779. Ruling posted on #1780. Plan: assign to B8c after #1779.
- 06:24Z Hourly check: dev is 518988e8; #1778 clean, with the parent; #1779 a draft; B8 idle since 05:34, nudged. Trigger prompt updated.
- 06:25Z B8 #1766: alive; WIP pushed fix/1766-cif-collapse 93c27e95. Breakpoint version: zero-inflated now exact; Geometric unchanged (3.5e-9). Without breakpoints, 3 scans trail dev. Full table 21/40; keep/drop rule, then the PR.
- 06:46Z B8 #1766: the breakpoints were dropped per the rule (2 new 6e-5 large-t failures) though they fixed much (5 flags vs 83, +14%). Final = 93c27e95. Asked: push the breakpoint branch with no PR, a side-by-side 'alternative' section in the PR for the maintainer, and list the CIF monotonicity drops at the top.
- 07:24Z Hourly check: no change on dev (518988e8); #1778 with the parent; both #1766 branches pushed (collapse 93c27e95, breakpoints 5df3830b). No failures. Trigger prompt updated.
- 07:56Z B8 #1766: follow-up #1781 filed. Final: 45 flags vs dev 83; drops in t on 9 models vs dev 48 (2 new, 1 larger). A 3rd red test (bounded monotonicity; same on dev to the digit). 1204 passed / 3 red. LR +7%. PR next (needs a decision).
- 07:57Z #1782 (#1766) head 8487d1ed spot-checked (clean, 4 files); forwarded to the parent as NEEDS A DECISION (3 red, drops in t, breakpoint alternative). B8 running a fresh independent review.
- 07:58Z The parent held #1782: worse-than-dev cases, the new drops and the discrete vector must be removed (correct answers first); bounded-monotone folds into #1781. Relayed to B8 (review first; escalate only if impossible); suggested an additive correction on [0,F/64] keeping dev's [0,F] computation.
- 08:01Z B8: prototype 'dev's [0,F] rule unchanged, only its lowest subinterval replaced by log-p'. Early: collapse ≤1.8e-12; zero-inflated, Geometric, f0+gamma and cliff equal dev. Full table and sweeps running. Asked it to check the vector path's shared subintervals, monotonicity, then a new commit on #1782 and a re-review.
- 08:07Z #1778 merged (dev 54d153a6; joint 607 + 1948 + conformance 1491 + doctests 23, no failures). #1746 and #1772 closed by hand. The parent's queue is empty; #1782 held (B8 prototyping dev-preserving fix).
- 08:11Z MAINTAINER: #1690 = one combined PR, mpmath>=1.3 a runtime dep. Relayed to B0 (FF edge-start-walk to combined, merge dev 54d153a6, re-record the after side, re-check ExpoWeibull, body). The parent is recording the JF after part on 3f8c9b18. Answered the parent: #1778's slow version is correct (B4 evidence).
- 08:13Z MAINTAINER: #1778 confirmed (the slow, correct version stays; DECISIONS rows approved). Noted on #1775. Asked B4 for a docs-only PR adding the maintainer's approval to the two DECISIONS rows.
- 08:13Z B0 #1690: FF to combined; mpmath dep, changelog and DECISIONS done (fe89d3cd); merged dev -> c87d688b; after side re-recording; LR suites running. Asked B0 to confirm no snapshot case reaches univariate/joint (#1778 changed it since the 75e96599 before side). Asked the parent whether the maintainer's decision covers the walked-parameter refinement.
- 08:14Z The parent settled the walked-parameter refinement: accepted (DECISIONS decided, 12 Dec), on condition of a test with an independent profile confirming WeibullAH's crossing at 0.00129. Relayed to B0.
- 08:14Z #1783 (B4, DECISIONS approval note) head 7c40f376 spot-checked (clean, 2 lines). Forwarded; merge it before #1690/#1782 re-merge.
- 08:14Z B0 confirmed no snapshot case reaches univariate/joint (JointFrailty is recurrent); the before side at 75e96599 stays, with the off-path list going in the PR body. (B0's 'refinement stays proposed' predates my relay of the parent's acceptance.)
- 08:14Z #1783 merged (dev 501a83e2). Told B0 (re-merge; mark the refinement decided; add the test) and B8 (merge 501a83e2 when pushing the new #1782).
- 08:16Z !! B0: WeibullAH crossing at 0.00129 is spurious (α pinned at max double; the true profile is flat at D=16.19 as β->0, so the true bound is 0). This reverses the walked-parameter refinement. Recommended to the parent: withdraw it, test expects open, independent-profile test, separate issue for a declared β->0 LimitFit. B0 to prototype locally and re-measure JointFrailty with full rule (1).
- 08:16Z The parent withdrew the walked-parameter refinement. Filed #1784 (WeibullAH β->0 LimitFit). Relayed to B0: withdraw, test expects open at edge 0 with the warning, plateau test, no other snapshot moves, JF re-measure. #1690 head ec854f64.
- 08:22Z B0 prototype (full rule 1): WeibullAH 1e-10 β -> [0, inf] open with a warning; renamed test; plateau test; JF count unchanged 40/40. Told it to push onto #1690, re-record the cases the refinement affected (after side was at c87d688b with the refinement), and check the warning wording.
- 08:23Z #1690 head bf1d283f: refinement withdrawn (DECISIONS), WeibullAH test now expects open at 0, plateau test added; JF count 40/40. After side re-recording all 60 at bf1d283f (restart at 08:11 killed the c87d688b run). The warning-text point is pending.
- 08:24Z Hourly check: dev is 501a83e2; no failures (B0, B8 working); trigger prompt rewritten for the maintainer decisions and the withdrawal.
- 08:25Z #1690 head 8938d6c9 (withdrawal + warning text). The after side is being recorded fresh at 8938d6c9; LR and precision suites running; quiet JF timing after.
- 08:32Z MAINTAINER #1730: parametric_bootstrap as a distinct method; CrowAMSAADiscrete deprecates 'bootstrap'; fleets offer both. Decision posted on #1730; assigned to B7.
- 08:33Z B7 #1730 plan approved: 3 PRs (engine + PRM + HPP exact test; renames/deprecations; other single-series models). Notes given on maturity_projection's default and release_time_cb's change of meaning.
- 08:39Z B8 #1782 review done. Hybrid: discrete test passes; the zero-inflated single-call and bounded drop are pre-existing (dev fails too), into #1781; tests stay as written (red -> needs a decision); single calls 1.9x dev; eps² floor flagged. Table and sweeps still running.
- 08:45Z #1730 ruling (mine): release_time_cb one system = shim with FutureWarning to v0.34; several systems = case bootstrap now + one-release FutureWarning saying the meaning changed. Engine percentile / failed-refit changes accepted, documented. Told the parent.
- 08:45Z The parent agreed the #1730 rulings, adding that the changelog says plainly fleet release_time_cb values change, with the past-half rule and one before/after example. Relayed to B7.
- 08:50Z B7 #1730: PR A content pushed (engine Simulation, PRM parametric_bootstrap with HPP exact laws, discrete growth rename, release_time_cb, maturity defaults). Approved A then B; asked for a DECISIONS note on the maturity loop and the discrete-growth calibration study named and run locally if cheap.
- 08:51Z B0 #1690 8938d6c9: targeted LR + precision 854 passed, 0 failed; JF flat test green. After snapshot 23/60.
- 09:06Z MAINTAINER: package-wide, 'bootstrap' = resample the data, 'parametric_bootstrap' = simulate from the fit. Asked B7 for an audit (file:line) before code, moves under the deprecation pattern, DECISIONS + Conventions.rst, and a cheap conformance check.
- 09:23Z B7 #1730 PR A: review fixes at 9bc1f20; targeted runs + re-review running. Audit (package-wide bootstrap rule) still awaited.
- 09:24Z Hourly check: dev is 501a83e2; #1690 clean at 8938d6c9; B0, B7 and B8 working; no failures. Trigger prompt rewritten (bootstrap naming rule, #1730).
- 09:25Z B8 #1782 hybrid at 1042ba28: no case worse than dev; sweeps 52 vs 83; drops 16 vs 48 with none new; vector/single no worse. 4 red tests, all identical on dev (pre-existing, #1781). LR ~1.7x. Re-review + suite running, then body; then forward as needs a decision (xfail of the pre-existing reds).
- 09:34Z B7 audit: one more site, BinomialRegressionModel (binomial_regression.py:57/675/834/853), into PR B. Everything else resamples or was already handled. Approved: rule in PR A; PR B = BinomialRegression + conformance check (Simulation.draw raises) + Closes #1730.
- MAINTAINER (09:39): the bounds work is v0.33. Close the gaps, Fable review on every PR, independent-value tests, then release prep (the go-ahead is still the maintainer's).
  Assignments (all told the Fable rule):
  - B0: #1690 -> #1773.
  - B8c: #1779 -> #1780 (investigating now).
  - B4: #1729 -> #1784 (after #1690).
  - B5: #1768 -> the #1687 flip.
  - B7: #1730 A, B.
  - B8: #1782 -> #1739 (evidence first).
  - Release prep: the first free child (likely B7). Not blockers: #1781, #1775. Waiting on the parent's Bounds Survey rebuild after #1690.
- 09:40Z B0: the Fable review of #1690 is running (model fable works). Snapshot 31/60. ExpoWeibull case 21.5 vs 9.9 min (50-digit checks), to be noted in the body.
- 09:40Z B8: Fable review on #1782 running. #1739 ruled: keep as a documented limit (pin the upper end, a test that the second component is real, a docs sentence), after #1782.
- 09:41Z B7 #1730 PR A: Fable review running on 69fea6b (finite-fault failure-truncated windows drawn exactly, per Cox & Lewis §2.3); targeted runs re-running.
- 09:41Z B4 #1729 design approved (population_ff/population_cb; ML marginal inside; closed form for linear paths; nonlinear/accelerated/noise-free refused as gaps). Added: wald (delta) and bootstrap (unit resample) or refusals, conformance registration.
- 09:41Z B5 #1768: the paper is unreachable; the refusal stays (only where proven); write-up on the issue, left open 'needs the paper'; asked the parent whether the maintainer can supply the PDF. B5 free; asked the parent: another gap, or release-prep groundwork?
- 09:41Z The parent agreed on #1768 (refusal stays, check the message; asking the maintainer for the PDF). B5 = v0.33 release-prep owner: groundwork now (Contributing release section, calibration selection + runtimes + BY_HAND, docs -W, lint/mypy/doctests on dev, report failures); then the #1687 flip.
- 09:42Z B5 posted the #1768 write-up (issue left open, needs the paper). Its release-prep assignment was sent just before (messages crossed).
- 09:43Z B4 #1729 naming -> induced_ff/induced_cb approved; docstrings cross-reference induced_life; a test that they agree where no path returns.
- 09:45Z The parent filed #1785 (post-v0.33: Bayesian intervals via a generic PyMC Op). Not assigned.
- 09:48Z #1786 (B5, #1768 wording) head 9dca14e9 spot-checked (clean, 4 files, Fable ran: 2 bugs + 4 nits fixed). Forwarded. B5 doing release-prep checks.
- 09:52Z B8c #1780: cause = the extreme at a corner of the region and the AH support (H,h>=0), not a flat valley; Newton leaves the support. Fix: an SLSQP fallback onto region ∩ support -> 7.67167821. #1780's 7.6716707 was unconstrained; awaiting the support-enforced reference. Asked: correct #1780 if it differs, the BLAS-thread test, other-model impact, PR after #1690.
- 09:59Z #1786 merged (dev a4ff48fa); #1768 stays open. Told B0 and B8 to re-merge.
- 09:59Z B4 #1729: bounds/degradation-pop-lr fe39051 pushed; induced_ff/induced_cb; LR checked vs an independent dense-MVN profile to 1e-9 (incl. singular Σ). Slow/degradation/conformance + Fable running. Check wald/bootstrap/registry at the PR.
- 10:00Z B8c #1780: support-enforced ref 7.6716707434 (#1780 stands); fix gives 7.67167821 / 7.67167147 (1 / unpinned BLAS), one-sided matches; only the 7 AH models are affected. BLAS agreement to _lr_hair (1e-6 log), not bit-identical; approved pending the parent's OK; asked the parent.
- 10:01Z The parent accepted #1780 (same within _lr_hair; tests at 1 and 4 threads for two- and one-sided; warning absent; Fable; AH conformance + univariate regression). Relayed to B8c.
- 10:03Z B5 release-prep report: calibration = all 75 groups (~77 runner-h, ~3 h wall; 2 BY_HAND); lint and mypy pass; doctests 1959 passed; docs -W FAILS (4 tiny warnings). B5 making a docs PR + black target-version. Forwarded to the parent.
- 10:06Z B0 #1690 Fable review: 5 defects fixed with tests (50-digit censored under truncation; far root re-found by the side search; tail cancellation; warnings; end-solve order); uncommitted -> told to push now; re-record cases reaching far-root/end-solve.
- 10:07Z #1690 head e4b8926b (review fixes 33af972c + dev a4ff48fa). Re-recording all 60 after-cases. JF after part (3f8c9b18) stale vs the fixes -> B0 to time a JF record itself, else the parent re-runs.
- 10:07Z B0: the JF record at e4b8926b started 10:07 (60-min cap, busy box); verdict by ~10:40.
- 10:09Z Posted the #1780 support-enforced reference comment (for B8c; its POST was denied). B8c's test fails without the fix, passes with it. The critical_value bias = PR #1569 (held since 3 Dec); asked the parent to revive it after #1690 (B0).
- 10:09Z #1780 branch head corrected to ef9fd7ab.
- 10:10Z The parent revived #1569 for v0.33, assigned to B0 after #1690 (50-digit test 1e-1..1e-16; re-record under #1690; every inward/nan move explained; Fable). B0 order: #1690 -> #1569 -> #1773.
- 10:11Z B8c #1780: AH LR conformance 63 passed; snapshotting the 7 AH cases (8938d6c9 vs branch); Fable running. Told it to re-record on the new base after #1690 lands.
- 10:14Z B4 #1729 at c5a4f43: induced_cb offers lr/wald (delta; refused on singular Σ)/bootstrap; ML fit via Woodbury (0.02-0.07 s); tests vs hand delta, hand bootstrap, induced_life agreement; registry done. Fast 16 pass; slow/suite/conformance + Fable running.
- 10:16Z #1787 (B5 docs -W fixes + black target) head e009f495 spot-checked (clean, 4 files; sphinx 0 warnings; Fable clean). Forwarded.
- 10:17Z #1787 merged (dev 273efced). B5: audit changelog/DECISIONS for merge damage (the v0.19 break was 0a91e609 on 3 Dec, pre-#1765). Told the parent.
- 10:17Z MAINTAINER CHANGE #1690: mpmath OPTIONAL (surpyval[precision]); without it far roots are open with a warning naming the root and the install/alternatives; tests both ways; changelog, DECISIONS, docs; snapshot recorded with mpmath. Relayed to B0.
- 10:24Z Hourly check: dev is 273efced; all children working (B0, B4, B5, B7, B8, B8c); no failures. Trigger prompt rewritten for v0.33.
- 10:27Z B8c #1780 snapshot: 6/7 AH identical; WeibullAH: target fixed, one-sided within _lr_hair, 0.2-level ≤2e-14, cs_cb lower 1e-75/1e-166 -> 0.0 (correct: the region is unbounded in ΔH), now warns 'unsettled'; asked for an honest wording + a test.
- 10:27Z B4 #1729 131967a (dev 273efce): the first Fable found 6 defects, all fixed with tests (LinAlgError, a false noise refusal, the Z-only stress refusal, LR at ends via arctan(z), Wald quoting). Second Fable + targeted queue running.
- 10:28Z !! B8c #1780: the cs_cb lower 0.0 may be PAST the region's extreme (D rises to 11.4 at ΔH 5000; crit 5.41 crossed between 55 and 800). Blocking until resolved; asked for a fallback check D<=crit on the returned point + a pinned ΔH*.
- 10:30Z B0 #1690 head 1b81b126: mpmath optional done (lazy, [precision] extra, warnings, both-ways tests). The e4b8926b re-record stands. 1 targeted failure being investigated; Fable after the snapshot.
- 10:31Z #1788 (B7, #1730 PR A) head 10649da8 spot-checked (clean, 22 files; Fable clean after fixes); forwarded. B7 -> PR B.
- 10:35Z !! B8c: WeibullAH likelihood UNBOUNDED (alpha->last event, beta->inf; D ~ -2 log beta). The fit is a local max. The cs_cb 0.01 0.0 is a real region point (the old 1e-166 was short); the thread dependence remains there. #1780's qf fix stands. Approved: a new issue (B8c drafts, I file) + #1780 tests (qf corner, 0.05 cs witness; 0.01 cs excluded). Told the parent (blocker?). Told B8c to inform B4 (#1784).
- 10:35Z #1789 (B5 merge-damage fix) b38b06c3 spot-checked (clean, 2 files; Fable confirmed vs tags); forwarded (merge early). The parent on WeibullAH unbounded: not a blocker as a fix, but v0.33 carries the wall-rule warning if small (in #1780 or a small PR); the issue sweeps all AH baselines. Relayed to B8c.
- 10:36Z #1789 merged (dev dbf5fe94). Asked B7 to re-merge #1788 (docs-only conflicts; the parent's run on 10649da8 stands).
- 10:37Z Filed #1790 (AH unbounded likelihood; 6 of 7 baselines). B8c to cite it, say whether the wall-rule warning is small, and confirm B4 was told.
- 10:37Z B8 #1782 at 97b615ef (dev a4ff48fa): re-review fixed 2 regressions (LRU-evicted subinterval -> NaN; subnormal F log(0)). One cancellation worse-than-dev case (4.5e-10 vs 1.6e-10 rel, 3e-18 abs) -> to the parent. Single calls 1.6-4x. Reruns + Fable pending.
- 10:38Z B8c: #1790 cited (5d3fbd21); B4 told. The wall-rule warning is NOT small (150-300 lines) -> waits with #1790; v0.33 gets a Known-issues changelog line + AH docs note in #1780. Asked about a small rewording of the misleading 'refit' text for WeibullAH beta upper. Told the parent.
- 10:41Z B0: JF record at e4b8926b >30 min -> asked the parent to record it (push to scratch/jf_parts/after_e4b8926b/). The second Fable review on #1690 found 3 defects + 2 likely; being fixed with tests. B0 to confirm JF is unaffected.
- 10:45Z B8c #1780 6020f27a: the Fable medium finding fixed (fallback gated to _LR_JUST_OUTSIDE=0.05; cs_cb back to base). Ruled: drop the xfail engine test (expectation -> #1790 comment); keep the witness; docs say bounds can fall short. No misleading refit text found.
- 10:46Z B0 #1690 c3083b9d: the second Fable review's 5 findings fixed with tests (+1 answered as conservative). Precision 41 / 11+30skip. Snapshot e4b8926b stands except parts carrying old rejected-root warning text (to re-record). Targeted suites running.
- 10:47Z B8c #1780 3248f863 (xfail dropped; docs say bounds can fall short). Posted B8c's witness comment on #1790.
- 10:47Z B0: JF unaffected by the c3083b9d fixes (reasoned: same far-stop text, no rejected-root or edge-branch paths); will verify by recording at c3083b9d and diffing against the parent's e4b8926b part.
- 10:52Z #1788 re-merged to 61a6babe (verified: only DECISIONS/changelog differ from 10649da8; clean). Told the parent. PR B well along.
- 10:59Z B4 #1729 a27958b: the second Fable review fixed (noise refusal = the likelihood's condition; Wald warning leak; Newton polish + warning; bootstrap refused at singular Σ (Andrews 2000); refusal messages). Caught the polish narrowing an edge LR band [0,1]->[0,0.205]; fixed + pinned. Third Fable + queue running.
- 10:59Z B7 #1730 PR B pushed (bounds/1730-parametric-bootstrap-b, stacked on #1788): 6 single-series models + BinomialRegression rename + conformance check (1048 passed). Targeted + Fable running; PR after.
- 11:05Z B8 #1782: Fable (vs 1042ba28) checked against 97b615ef: 4 reds unchanged; subnormal fixed; 5e-324 vs 0 recorded; 2nd cancellation case (1.6e-19 abs); bounded drop qualified in changelog; f0+offset -> #1781; speed 1.6-6x. Reruns pending, then the body + head.
- 11:07Z B8c #1780 gated: univariate regression 3311 passed, 0 failed; 6/7 AH identical; WeibullAH: target fixed, one-sided within _lr_hair, others ≤2e-14 or 1.8e-9; no cs_cb lower change. Ready; PR after #1690.
- 11:24Z Hourly check: dev dbf5fe94; #1690/#1788/#1782 clean; no failures (B0 queued a JF re-record at c3083b9d). Trigger prompt rewritten.
- 11:42Z B4 #1729: a false 'may fall short' warning at a bound equal to a declared end. Ruled (A): a 3-line engine fix in #1729, but on top of #1690 (which rewrites search.py); unit test; flagged. Everything else green.
- 11:42Z B4 #1729 15bdadd pushed; fourth Fable + final runs; PR without the engine change, which is added after #1690 (TODO: tell B4 when #1690 lands).
- 11:47Z B7 #1730 PR B: Fable found 2 high + 3 medium, all fixed in e933b89 (JM/LV no-max refits per the #1684(b) rule; CS failure-truncated refused; refusal wording; JM O(n)). Re-review + queue running.
- 11:51Z #1690 70f21f56 spot-checked (clean, 30 files, mpmath in the extra); summary to the parent with 2 calls: the JF timing margin (50 s/60) and the ExpoWeibull band follow-up issue (scoped after #1779). JF part pending the parent.
- 11:52Z The parent: keep the JF 60 s limit (count is the guard); file the ExpoWeibull band follow-up (after #1779), with a Known-issues line in v0.33 if not fixed. Relayed to B0 (add the Known-issues line in #1690). The parent's JF run is still going.
- 11:52Z Filed #1791 (far band extremes at 50 digits, after #1779) for B0. B0 to add the Known-issues line to #1690.
- 11:53Z #1690 head 2c41c6b6 (Known-issues section citing #1791). JF parts pending (the parent's at e4b8926b, B0's at c3083b9d).
- 12:02Z B4 #1729 2826998: the fourth Fable review found 5 real issues (time-origin sensitivity, rss cancellation at σ²=0, a local max 17 short, the Newton warning, no-max bootstrap refits), all fixed with tests. Fifth Fable + queue running.
- 12:24Z Hourly check: no merges since #1789 (dev dbf5fe94); #1690/#1788/#1782 clean. Pinged the parent (#1788 run, the JF part not yet pushed), B8 (#1782 body), B7 (PR B).
- 12:24Z The parent: #1788's full run and the JF part at e4b8926b are both running (load 5); it will merge #1788 if green, push JF, then test #1690 at 2c41c6b6. B7 PR B: Fable clean at 1e9c749; the queue (~38 min+) is running; PR after.
- 12:32Z B8 #1782 at 6bc56739 (dev dbf5fe94): table/sweeps match (52 vs 83, no new drops); 4 reds = dev; #1781 commented; a third dev-wrong case (Weibull lfp vs LogNormal at t=inf; head 5.7e-7 consistent, dev negative/inconsistent). Fixture/timing runs last; then the head.
- 12:47Z The parent pushed the JF after part (37a7ada9). One move: JF param idx3 upper at 1e-10, inf -> 50.38 / 49.51. B0 must confirm with an independent profile (D=crit, above beyond, nuisances not far) in the PR body before merge.
- 12:49Z #1782 head 6bc56739 spot-checked (clean, 6 files); forwarded as NEEDS A DECISION (4 pre-existing reds; 3 both-wrong cases; ~1.65x LR; floors). B8 -> #1739.
- 12:49Z The parent decided #1782: strict xfail on the 4 reds citing #1781; the 3 both-wrong cases accepted (list in #1781); cost accepted (#1781 note); floors accepted with comments + tests. Relayed to B8. The parent tests #1782 after #1788, before #1690.
- 12:50Z B8 opened #1792 (closes #1739 as a documented limit) at 2a5db08c; 17 passed; Fable running. Pending the #1782 xfail/comments push.
- 12:54Z #1793 (B4, closes #1729) head cb4039e1 spot-checked (clean, 9 files; 5 Fable passes); forwarded. The engine fix to add after #1690. B4 -> #1784 after #1690.
- 12:54Z The parent on #1793: (a) a falling-quadratic shift issue for B4 to draft; (b) the noise-floor refusal must say what/why/what-to-do + a DECISIONS row; (c) studies fine. Relayed. #1793 tests after #1788.
- 12:56Z #1793 d0fbb92: noise-floor refusal what/why/what-to-do ('rescale' dropped, correctly). Filed #1794 (quadratic crossing depends on the time origin; pre-existing). Told the parent and B4.
- 12:56Z The parent wants #1794 in v0.33 if small -> assigned to B4 now (first passage after unit start; shift-invariance + hand first-passage tests; else Known issues). The parent tests #1793 at d0fbb92 after #1788.
- 12:58Z #1794 NOT small (time = age; the defect is the crossing direction; ~6 files). The correction is posted on #1794 and it's retitled; B4 makes a tiny Known-issues docs PR; the full fix is post-v0.33. Told the parent.
- 13:02 #1795 (B4, #1794 Known-limitations docs) head fb41594 spot-checked clean (dev ancestor, docs-only, attrs exist) -> forwarded to parent. #1794 stays open.
- 13:01 parent merged #1795 -> dev ad263dc4. Posted note on #1794: _failure_side private, fix should publicise or drop reference.
- 13:02 B8 #1782: scale>0 guard needed (test+comment). eps² floor appears dead in hybrid -> told B8 remove if CR+multistate identical, rerun targeted+table (~1.5h), stop if anything differs. Parent informed (amends its 'floors kept' ruling).
- 13:03 parent: #1788 RED (test_exact_intervals::test_refusals_name_an_alternative_that_works expects old method list). Sent B7 fix: update expectation, grep whole tree, rerun, rebase PR B. Parent will rerun univariate/parametric + hits.
- 13:04 B7: #1788 fix = test_exact_intervals.py:454 only grep hit; running targeted; will merge (not rebase) into PR B and send heads.
- 13:06 #1792 (B8, #1739 doc limit) head 4a518153 spot-checked clean, Fable independent profile confirmed ends -> forwarded to parent (DECISIONS By column 'coordinator, proposed' flagged for ratification).
- 13:06 parent merged #1792 (4a518153), ratified #1739 row; B8 to change 'proposed'->'ratified by parent, 12 Dec 2026' in #1782. #1739 stays open (post-release global search).
- 13:16 B8 #1782 head 9700313a: floor removed (identical), guard test, DECISIONS rows, #1781 note. BLOCKED: B8 auto-mode classifier refused strict-xfail edit -> escalated to parent/maintainer; not worked around. Full table + targeted running.
- 13:20 B8 #1782 head 1348f577: 4 strict xfails citing #1781 (35 passed, 4 xfailed, lint clean). Approval check: denial 13:15:15, B8 turn ended, session resumed 13:15:48 with no peer message (consistent with the blocked-call approval prompt), same call then accepted. Awaiting final4 table + targeted before/after.
- 13:25 hourly: dev eb294d6e. #1782 1348f577 clean; #1788 61a6babe (B7 fixing, mypy fixed on B, idle awaiting run); #1690 2c41c6b6 (B0 running JF terminal_shape profile); #1793 d0fbb924. No failed children. Trigger prompt refreshed.
- 13:43 #1788 fixed head c0587452 (only test_exact_intervals beyond dev) spot-checked clean -> parent for univariate/parametric rerun. PR B merged A, broader run going, then opens.
- 14:13 MAINTAINER (via parent): #1782's 4 reds -> FIX them (no xfail/move/tolerance). Relayed to B8: revert xfail commit, breakpoints at known support/offset/f0 points mapped to u, single==vector, test4 at u=f0/F_k; no worse than dev, Fable, before/after; stop and report if a disproportionate redesign is needed.
- 14:15 B0: JF idx3 upper at 1e-10 NOT confirmed; converged profile plateau D≈5.1 (shape 5-15), unconverged beyond -> likely artefact; #1690 would regress inf->finite. Told parent HOLD #1690. Told B0: converge to 50+, find engine path, fix leaves side open when inner fit unconverged, test, re-check all inf->finite rows.
- 14:15 parent agrees hold #1690; added: general fix (unconverged crossing not kept) + recheck all inf/nan->finite rows of 60-case snapshot vs independent converged profile. Relayed to B0.
- 14:18 B8 #1782: xfail reverted (head 88f5b92c). Prototype wip/1766-cif-pieces 3049d942: known points as qagp breakpoints on u, log-distance at both ends of each piece (fixes earlier 6.4e-5 regression mode). Testing 4 tests, trials 13/30, full table.
- 14:21 B8 pieces prototype 3049d942: all 39 tests pass as written (incl 4 reds); trials 13/30 now <=1e-15. Running full table + 3x50 sweeps + targeted/fixtures/timing (~3h).
- 14:25 hourly: dev eb294d6e unchanged. #1690 2c41c6b6 HOLD; #1788 c0587452 clean (parent rerun); #1782 88f5b92c clean (pieces prototype running ~3h); #1793 d0fbb924. No failed children seen. Trigger refreshed.
- 14:28 #1796 (B7, #1730 PR B, Closes #1730) head 07d313bd, stacked on #1788, spot-checked clean -> parent; full suite after #1788. Maintainer items: JM boot N finite vs LR inf; per-cause direct bootstrap; LV psi<=0 dropped; DECISIONS row proposed.
- 14:27 parent on #1796: (a) accepted + docstring; (b) ok if per-cause 'bootstrap' resamples own data; (c) ok if psi<=0 draws use engine left-out rule (count, nan past half), confirm; (d) ratified. Relayed to B7.
- 14:32 #1796 head 69b33058 (rulings applied; (c) was NOT wired before, now is). Spot-check clean. Launched my own Fable review of the post-pass-3 delta before forwarding.
- 14:50 My Fable on #1796 delta: wiring ok, non-psi identical; MEDIUM: psi block-check over-flags (whole block n+1..2n), now counted -> wrongly nan (repro seeds 1-3). Lows: _PsiNotPositive untimed uncaught; param_cb docstring; warn advice mismatch. Sent to B7 to fix before forward.
- 14:37 B0 JF trace: converged profile plateau ~5.1; JF _EXP_CAP clip (±700) breaks branch past shape 15; engine jumped to other branch (alpha64,theta1.5) -> converged local min D40.47 at 49.514 = false crossing (not unconverged). Far point shape 326.8 D≈0. Running cap 1e5 continuation. Forwarded to parent; told B0: branch-jump detection, cap-active rule across snapshot, far-point D<crit beyond crossing contradicts extreme.
- 14:38 parent rulings #1690 JF: (2) known inside point beyond crossing -> no crossing, run to it (far -> open); (1) confirm candidate crossing from continuation + own start, keep only if D>=crit from all; (3) overflow-guard flag as third check. Tests + 60-case recheck + Fable. Relayed to B0.
- 14:40 B0: parent rule (2) = hull, contradicts maintainer first-crossing (#1690 step1, #1739 row). Decided (a): first crossing + (1) + (3). Told parent (hull = separate maintainer decision post-v0.33).
- 14:41 parent withdrew rule (2); (a) confirmed: first crossing + (1) + (3). No hull in v0.33.
- 14:43 B0 JF confirmed artefact: cliff at alpha≈109.1 (alpha·w=700 _EXP_CAP); flat branch unreachable past shape 15; engine lands on alpha≈64 branch. (1)+(3) combined catch it (re-solve from carried start hits guard -> open). Told B0 go: generic LikelihoodProblem guard hook, JF impl, tests, list other capped likelihoods for follow-up issue, snapshot rows, Fable.
- 14:46 #1796 head e99c8655: psi over-flag fixed (first bad gap only), lows fixed, Fable clean; spot-check clean; shared _warn_undetermined takes instead -> flagged to parent; forwarded for full suite after #1788.
- 15:25 hourly: dev eb294d6e. #1690 70f15969 (B0 WIP, running); #1788 c0587452 (parent rerun); #1796 e99c8655; #1782 88f5b92c (B8 runs); #1793. No failed children. Trigger refreshed.
- 15:27 B0 #1690 04bf63de: guard_count hook (JF quadrature node cap 4000 / range / mode), _lr_confirm_root at candidate crossings; JF idx3 upper now inf + warning; 95% unchanged. Cost 1189s (over 60s JF limit) -> told B0 limit decides (open/refused, never unconfirmed finite), report costs, order starts, snapshot rows w/ reasons.
- 15:44 parent: #1788 univariate/parametric+renewal 3242 passed; conformance/test_options.py >1h46 unfinished (was minutes). Asked B7 for timings, durations, cause, and a fix (small n_boot / once per model / stub) without loosening.
- 15:46 B7: options runs were not-slow (~280s); file is 12368/14336 slow on dev; #1788 adds 9 tests (3.2s). Likely parent ran full slow sweep. B7 timing full file dev vs c0587452. Relayed to parent.
- 15:51 parent merged #1788 (c0587452) -> dev 0bb09ce3. options slowness = full slow sweep (parent's error). #1796 full suites running at parent. Told B7 stop timing.
- 16:25 hourly: dev 0bb09ce3 (#1788 in). #1690 f837d7e1 (B0 idle since 15:28), #1796 e99c8655 (parent full suites), #1782 88f5b92c (B8 idle since 14:20), #1793, #1779. Pinged B0 and B8 to check background runs survived restarts.
- 16:26 B0: restart at 16:24 killed jobs; resumed (re-record 10/60 kept, ETA 1.5-2h; JF timing ETA <20min).
- 16:27 B8: restart killed #1782 runs before results; relaunched resumable chunks, 2 runners, self check-ins; ETA 2.5-3h (~19:00-19:30).
- 17:01 B0 #1690 f3b14c74: confirm step 1.8s (guard on first start); tests pass (engine-level, plateau pin 1e-4); Fable running; re-record 49/60. Asked B0 about the 930s total vs JF 60s limit (where applies, dev time, what fires).
- 17:21 B0 #1690 e9ffc37c: Fable found 8 issues on confirm diff, all fixed+tests; asked 2nd Fable pass. JF timing dev 405s vs head ~950s (no per-bound limit; 60s is a test). Snapshot pre-fix 59/60 unchanged; re-record at e9ffc37c ETA 1.5-2h. Asked parent: accept 2.3x + follow-up, or cut?
- 17:24 parent accepts #1690 JF timing for v0.33; filed #1797 (follow-up). Told B0. Parent tests #1690 at final head after 2nd Fable + re-record.
- 17:25 parent: #1796 full suites stage 1/3 (~1.5h in). #1793 & #1690 dirty vs dev 0bb09ce3 -> told B4, B0 to merge dev (no rebase). #1782 88f5b92c clean, awaiting B8 final.
- 17:27 B0 merged dev into #1690 -> 96cf9a33; re-record restarted on merged head (ETA 1.5-2h); 2nd Fable on e9ffc37c delta.
- 17:28 verified #1690 head is c4227155 (B0 said 96cf9a33 - wrong short hash), clean, contains dev.
- 17:26 hourly: dev 0bb09ce3. #1690 c4227155 clean; #1796 e99c8655 clean (parent suites); #1782 88f5b92c clean; #1793 dc0a607c clean (dev merged, awaiting B4 report); #1779 dirty (after #1690). Trigger refreshed.
- 17:34 #1793 dc0a607c (dev merged, tests ok) -> parent, after #1796.
- 17:42 B0 2nd Fable on fixes: 4 defects/likely fixed + test param; plain bounds bit-identical. Known limit: only carried branches. Told B0: 3rd Fable pass (stop if clean/lows), known limit in body + changelog Known-limitations + pinned tests (no xfail).
- 17:43 B0 #1690 head c0cead8b; re-record on it.
- 17:45 B0 #1690 5d90b8d0 (tests/docs only on c0cead8b): known-limit tests pinned, changelog Known issues+Fixed, DECISIONS row. 3rd Fable running; re-record on c0cead8b.
- 18:01 B0 3rd Fable: 1 likely defect (failed start judged guard at carried point) fixed -> 93d097c8; ExpoWeibull 1e-10 beta 2.31e6->inf (improvement). Launched my own Fable on 5d90b8d0..93d097c8 engine delta; no 4th full pass.
- 18:20 My Fable on #1690 93d097c8: nan-guard fix right; plain models identical; MEDIUM: finite-valued guard on carried start still opens side (JF node-cap path finite). Told B0: only root's own start may return guard; carried guarded ignored; tests const-500 & garbage-min; docstring; rerun JF rows only.
- 18:17 B0 #1690 7bc24db3: only root returns guard; tests. Asked: synthetic finite-guard case head inf vs dev nan (warning? regression?), nan-guard case dev 0.707 vs head 1.163 vs true value. JF row re-record ~2h.
- 18:19 B0 asks parent to record JF row at 7bc24db3 (7500s, can't survive restarts). Relayed to parent.
- 18:22 B0 edge cases: (2) head exact, dev silently narrow (improvement); (1) head inf+warning vs dev nan+warning, per maintainer step-1 rule -> document, not change. Agreed. Awaiting 60 record + body + final head; parent records JF row.
- 18:24 parent started JF re-record at 7bc24db3 (18:15, ~2h), will push to claude/clever-einstein-8rueu3 scratch/jf_parts/after_7bc24db3/ + sha256. #1796 stage 1 running; #1793 queued.
- 18:25 hourly: dev 0bb09ce3; #1690 7bc24db3, #1796 e99c8655, #1782 88f5b92c, #1793 dc0a607c all clean. Trigger refreshed.
- 19:08 B0 stop-report: c0cead8b spread selection made offset corner (gamma=x(1), D=-1e-6) a 'branch' -> Gamma[offset] beta lower 0.195->0, LN[offset] mu lower ->-inf. Fixed b4152379 (branch needs D>fit+_LR_RESOLVED and not on data-set limit). WeibullAH coef_1 99% upper 0.0916->0.1033 and PromotionTimeCure theta 1e-10 2.91->3.94 = genuine branches (NM-verified). Launched my Fable on delta; asked B0 for unit test + JF unaffected confirmation.
- 19:10 B0: 3 direct acceptance-rule tests added (tests only); JF unaffected (guard decided first, no data limits) -> parent's JF part at 7bc24db3 stands. Awaiting my Fable + 4-case re-record + targeted suites.
- 19:11 #1690 head 2c0e84ae (tests only on b4152379).
- 19:13 parent merged #1796 (e99c8655) -> dev 81fda770 (17730+33544+613 passed). Closed #1730 by hand. B7 done. #1793 tests running at parent; JF re-record running.
- 19:15 B8 #1782: pieces p1 strong (none worse than hybrid; sweeps 0 flags vs dev 5/7); found 22s vector regression -> tolerance relative to whole incidence -> 0.75s; full eval restarted as p2 wip/1766-cif-pieces-2 13337491, ETA ~21:15. Then Fable, fold into #1782, merge dev.
- 19:35 My Fable on #1690 b4152379: F1 MED/HIGH threshold 1e-3 rejects genuine branches (a*a/1e4: 138.59 -> 1.6857 no warning); corner is -_LR_NOISE sentinel -> use d-d_hat < -0.5*_LR_NOISE. F2 on_limit dead for offsets + unit mismatch -> drop. Sent to B0 with tests.
- 19:40 B0 fixed F1-F3 -> cc2ec545 (wall test relative to fit; on_limit dropped; D=0 second max = branch). Resumed my reviewer to verify delta.
- 19:52 Reviewer: cc2ec545 clean (396 passed, rows reproduced). Lows: use absolute walk test d<-0.5*noise (d_hat>0 case), unused limits. Told B0: those + JF tests + body note, then final head.
- 19:56 parent merged #1793 (dc0a607c) -> dev 2d238560. Closed #1729 by hand.
- 19:26 hourly: dev 2d238560; #1690 cc2ec545, #1782 88f5b92c, #1779 draft. Trigger refreshed.
- 19:39 B8 #1782 head 8c8e49c2 (fix folded in): dead-point qf warning fixed; table <=2e-12; 3 dev-closer cases now exact; #1781 cases closed (Uniform(0,0.004), f0-offset, Gamma-f0 overflow); remaining as dev: Poisson slowness, Geometric jumps, subnormal. p3 eval + Fable running, ETA ~21:40.
- 19:54 B0 #1690 final 8e6bcbd9 (body done; 4-case record matches expectation). Spot: engine delta ok, but NO dev 2d238560, dirty -> told B0 merge dev + rerun LR/JF/conformance subset.
- 20:15 #1690 184417be (dev merged, clean, spot ok) -> parent READY pending parent's JF part diff.
- 20:25 PARENT JF part at 7bc24db3 (sha 9ae37d4b...) moves MORE: 99% terminal_shape upper 17.85->inf, coef_0 99% ±->inf; 1e-10 terminal_scale lower ->0, coef_0 ->±inf; all guard warnings mentioning carried points. #1690 HELD. Asked B0: stale text vs path; independent profile at new crossings; guard too eager (node cap binding while accurate)?
- 20:27 B0: guard warning text stale (only root returns guard); running independent profile w/ 4000 vs 2^18 nodes at new crossings. B8 #1782: Fable on 8c8e49c2 accuracy clean (0/992 off vs dev 122; monotone; single=vector); blocking speed 50-220x fixed in b0f0637c -> 2-15x dev; p4 eval restarted ETA ~22:30. Asked B8 for timing table for parent ruling.
- 20:26 hourly: dev 2d238560; #1690 184417be clean HELD; #1782 b0f0637c clean (p4 eval). Trigger refreshed.
- 20:48 B8 #1782 28f058e0: vector per-point accuracy pass (trial 44 2.7e-9 -> 1.6e-11; dev 99% off). p5 started. Told B8: Fable re-review of full 8c8e49c2->28f058e0 delta (no-worse, long-vector cost, monotone); stop-and-report before any p6.
- 20:55 B0 root cause: JF _mode Newton 200-cap stops short at large alpha -> wrong integral (cliff) -> all JF bounds past alpha~109 invalid; node cap innocent. Filed #1798. Plan: separate PR for #1798 off dev first (B0), then merge into #1690, redo profiles, parent re-records JF. Told B0 and parent.
- 20:57 parent agrees #1798 separate PR; asks: nonconvergence warn/raise naming unit+alpha; MLE/SE/95% LR bound unchanged; independent ref; changelog. Parent will re-record JF on dev after it lands. Relayed to B0.
- 21:06 B0 #1799 (Closes #1798) head d25d9e17: safeguarded bracketed Newton; mpmath-50 tests (11 fail on dev); fit neg_ll identical, params 7e-9 (accepted); profile terminal_shape level ~5.10 to 49.5 -> genuinely open. Node cap over-fires once mode right (B0 revisits guard in #1690). Asked: nonconvergence warning + test; SE + 95% LR bound; list changed values. Fable running.
- 21:26 hourly: dev 2d238560; #1799 0575d5a2 clean, #1690 184417be HELD, #1782 28f058e0 clean. Trigger refreshed.
- 21:52 B0 #1799 92b63d3c: Fable findings fixed + post-review alpha -300 overflow fix; fit MLE 3.8e-9, SE 1e-8, 95% LR bound same; nan per unit + warning; 27 mpmath tests (15 fail dev). Spot clean. Filed #1800 (node cap). Launched my Fable on full #1799 diff before forwarding.
- 21:56 B8 #1782 decision: vector calls shared-tolerance holes (b0f0637c worse than dev at 7 pts; 28f058e0 monotone break). Options A (loop per time; single==vector; 60-vec 3-10s vs dev 0.1-0.5; 2000-grid minutes) / B / C. Recommended A to parent (cost ruling needed); told B8 build A with timings.
- 21:58 B0 #1799 follow-up: MLE max 8.6e-9, SE 7.7e-9 (table in body); warning quoted (unit, alpha, fix; no issue no.); no stored values change. Awaiting my Fable.
- 22:00 parent RULED #1782 (A) w/ conditions: underflow floor fast test; vector==single bit-for-bit tests on model A/R1/trial44 + 1e-11; timings in body+changelog; follow-up issue (I file). Parent tells maintainer; >~1min 2000-grid -> asks maintainer. Relayed to B8.
- 22:03 B8 measured A: 20-70ms/time (100-3000x dev; 500 times ~30s). Over parent's line -> put A vs C to parent for maintainer. B8 holding; drafting follow-up issue text.
- 22:20 My Fable on #1799: core strong (0 worse than dev; fits unchanged); F1 gamma neg-alpha D+k<=0 all-nan silent; F2 warning swallowed in fit; F3 warning spam in LR (+misattributed 'so flat'); F4 added to #1800. Sent to B0.
- 22:23 B8 built A on wip/1766-cif-pertime c42a8fff (vector==single, mpmath ok, underflow fixed); timings 2000 grid 80-278s -> sent parent for maintainer; B8 to run evals/Fable on wip meanwhile, push only after answer.
- 22:25 hourly: dev 2d238560; #1799 92b63d3c, #1690 184417be, #1782 28f058e0 all clean. Trigger refreshed.
- 22:28 B0: #1690 prep merge w/ #1799 -> test_flat_profile 400-490s vs 60s limit (correct integrals now hit node cap). Approved (a): order #1799 F1-F3 -> #1800 node-placement PR -> #1690. Told parent.
- 22:53 B0 #1799 ce25c41a: F1-F3 fixed (FrailtyIntegralWarning collected per public call; bracket from 0; divergent case silent nan). Resumed my reviewer on delta. Re-told B0 #1800 (a) approved; start stacked branch. coef_0 99% 5.44: D=5.107<6.63 -> old bound not a crossing.
- 23:10 Reviewer: #1799 ce25c41a F1-F3 fixed, clean; lows (array blank, Hf unwrapped, ContextVar) -> #1800 stacked PR. Forwarded #1799 to parent.
- 23:13 B8 Fable on A: no regression; fixes 3-5 (cbfb9476 wip). Finding 1 (tiny incidence + steep fall, dev floor) -> chose (i): #1781 remainder, docs, pinned no-worse-than-dev tests. Told parent.
- 23:15 parent: agrees (i) except example 4 (1.5e-7 vs dev 1.3e-7 is WORSE) -> told B8 verify with 40-digit ref, fix or report for maintainer sign-off.
- 23:17 B8 (i) done 8ad7fa32 wip; ex4 re-measured 1.30e-7 vs dev 1.31e-7 (<= dev) -> resolved; told parent. Awaiting maintainer A/C.
- 23:18 B8 confirmed ex4 vs fresh 40-digit mpmath: branch 1.299e-7, dev 1.307e-7 (branch better 0.6%); 1.5e-7 was a misplaced number. wip 0edad2d1+. Awaiting A/C.
- 23:19 B8 wip head corrected to 29733d17.
- 23:26 hourly: dev 2d238560; #1799 ce25c41a (parent testing), #1690 184417be held, #1782 28f058e0 (A on wip 29733d17 awaiting maintainer); #1800 PR pending. Trigger refreshed.
- 23:37 B0 #1801 (Closes #1800, stacked on #1799) 7cde3f21: adaptive GK7-15 past cap, 1e-13; 1519 mpmath cases <=3.3e-13; 19 new tests; faster than dev where capped; flat test 46s on #1800 alone. #1690 engine still ~400s (136k evals). Lows from #1799 missing -> asked. Launched my Fable on #1801 delta.
- 23:40 parent: #1799 alone fails test_flat_profile (time); agreed merge with #1801 (stacked). Told parent #1801 status/plan.
- 23:42 parent: flat test on #1799 45.6s alone, >60s under -n4 -> margin flake; wants work reduced (evals/iters/time dev vs #1799 vs #1801) before #1801 merges. Relayed to B0.
- 23:45 B0: #1690 400s = fit-start L-BFGS-B in far region (390s); approved (a) skip fit start beyond dev's last step, after #1799/#1801, w/ snapshot+Fable. Reminded: #1801 itself 46s vs dev ~3s -> profile and cut first.
- 23:58 My Fable #1801: HIGH cliff sliver dropped (K=G=0 accepted), ~0.3% adaptive cases up to 6e-3, silent, sometimes worse than parent; fix seed edges at cliff (prototype <=8.9e-15). Lows: bit-identity logsumexp order; tolerance doc. Sent to B0.
- 00:15 B0 #1801 8e95f688: lows (e1e7cdba) + flat-test cost fix (1.8e308 edge probe no mode search) -> 33s ~dev, counts identical; -n4 recurrent ok. HIGH cliff defect not yet addressed (crossed) -> reminded B0.
- 00:26 hourly: dev 2d238560; #1799 ce25c41a, #1801 8e95f688, #1690 184417be, #1782 28f058e0 all clean. Trigger refreshed.
- 00:33 B0 #1801 ceaaf864: HIGH cliff fixed (seeded edges, underflow panel split rule; 4 inputs to 4.4e-16), lows fixed; 136 passed; flat 33s. Resumed reviewer on 7cde3f21..ceaaf864.
- 00:55 Reviewer #1801 ceaaf864: HIGH fixed (0 bad cases), but MEDIUM zero-width range ValueError/-inf (regression vs ce25c41a) + LOW e^w onset tail 3.5e-10. Sent to B0. Range cutoff remainder posted on #1800.
- 01:01 B0 #1801 ab3e650e: MEDIUM fixed (Laplace fallback), LOW fixed (e^w onset seeding); 139 passed. Resumed reviewer for narrow final check.
- 01:20 Reviewer final #1801 ab3e650e clean. Spot ok (contains dev + #1799). Forwarded #1799+#1801 to parent to merge together.
- 01:26 hourly: dev 2d238560; #1799 ce25c41a + #1801 ab3e650e with parent; #1690 held; #1782 awaiting maintainer. Trigger refreshed.
- 02:18 parent merged #1799 (eb1fd33d) + #1801 -> dev 0997c7d7; 3762 passed -n4, JF conf 192. Closed #1798; #1800 open (remainder; comment). Parent recording JF baseline on dev. Told B0 resume #1690.
- 02:26 hourly: dev 0997c7d7; #1690 184417be (needs dev), #1782 28f058e0 (maintainer). Trigger refreshed.
- 03:17 B0 #1690 4486a99b: dev merged; option (a) via levels_off marker (+last-point fit start); narrowed guard; flat test 42.7s alone/42.4s -n4; profiles: terminal_shape & coef_0 open correct; terminal_scale 1e-10 D 40.02/41.33 just below crit -> walking to 0. LR snapshot running (1.5-3h); Fable after.
- 03:20 B0: terminal_scale 1e-10 lower are real crossings (~1.24/1.10) -> parent's 7bc24db3 '0' was buggy. Risk: guarded point read 'above max' -> approved: guarded point = unsolved in above()/below; stub test; re-run only JF row; Fable after.
- 03:26 hourly: dev 0997c7d7; #1690 4486a99b clean; #1782 28f058e0 dirty (B8 merges dev on A). Trigger refreshed.
- 03:48 B0 #1690 281c83d0: guarded minimum = unsolved (nan); stub tests fail on 4486a99b; 703 passed; snapshots resumed after restart; JF row re-record at final head; terminal_scale engine bounds running.
- 04:26 hourly: dev 0997c7d7; #1690 281c83d0 clean; #1782 dirty (awaiting maintainer). Trigger refreshed.
- 05:26 hourly: dev 0997c7d7; #1690 281c83d0 (B0 active 05:19, unpushed work -> nudged to push + status); #1782 awaiting maintainer.
- 05:28 B0: all pushed (281c83d0; snap parts scratch/1690-lr-snap 060e16c2). terminal_scale 1e-10: lower 1.2224, two-sided [1.1037, 58475] (upper new, checking). ETA final head ~08:30.
- 06:00 B0 #1690 954f1f7c: Fable on 7b58b6c1..651aa890 found F1-F4 (cache/mark, missed branch, guard w/ nothing free, guarded hides unguarded) fixed w/ tests; 708 passed; terminal_scale 1e-10 bounds verified to crit at 1e-6. Launched my Fable on 651aa890..954f1f7c. Snapshot running; re-record affected + JF at 954f1f7c.
- 06:35 My Fable on #1690 954f1f7c: F1 incomplete (cache key needs level_at; end_deviance cache), F2 limit -> known limit doc, F3 incomplete (continued guard), F4 regression vs 651aa890 (silent crossing) -> rule: guarded lower & below crit => unsolved; tests; changelog. Sent to B0.
- 06:26 hourly: dev 0997c7d7; #1690 954f1f7c (fixes pending from my review); #1782 awaiting maintainer. Trigger refreshed.
- 06:40 B0 #1690 e1e44982: F1 (level_at key), F3 (continued guard), F4 (my rule), known limit, changelog; 714 passed; 84 bit-identical vs dev. Resumed reviewer on 954f1f7c..e1e44982.
- 06:55 Reviewer: #1690 e1e44982 CLEAN. Told B0: engine frozen; snapshot re-record + move list + body -> final head.
- 06:57 B0: fresh full branch LR record at e1e44982 (~2h) vs dev (72/83); then move list + body + final head (~09:00).
- 07:16 MAINTAINER chose (A) for #1782. Filed #1802 (fast vector cif). Told B8: merge dev, push wip to PR (no force), DECISIONS, cite #1802, full eval + final Fable, body, head.
- 07:26 hourly: dev 0997c7d7; #1690 e1e44982 clean (snapshot running); #1782 41dc8b96 clean (A pushed). Trigger refreshed.
- 07:42 B8 #1782 final Fable no blocking; F1 exception (remainder model 4 times worse than dev, abs <=2e-17) -> parent for ruling (rec accept as #1781 remainder). Cost note (12ms fixed single call, 10x cheap models) added to #1802.
- 07:45 parent ACCEPTED #1782 F1 as #1781 remainder w/ conditions (pin 4 times, no 'never worse' wording, DECISIONS). Relayed. Parent's JF dev baseline restarted 07:40 (~2h).
- 08:26 hourly: dev 0997c7d7; #1782 79cf5625 clean; #1690 e1e44982 clean (snapshot). Trigger refreshed.
- 08:47 MAINTAINER: v0.33 = #1690, #1782, #1779; #1780,#1784,#1687,#1773,#1569 -> v0.34. Faster #1690: forwarded e1e44982 to parent now (snapshot gates merge). B0 told freeze. B8c told merge e1e44982 into #1779.
- 08:50 Created milestone v0.34; assigned #1780 #1784 #1687 #1773 #1569. Told B5 (Known-issues docs PR), B4 (idle), B0, B8c.
- 08:46 Trigger prompt refreshed for trimmed scope; parent told.
- 08:56 B5 #1803 head b18b8d01 (docs, 4 Known-limitations lines; Fable done). Spot-checked; forwarded to parent, merge after #1690. Asked parent ruling: close #1687 with #1690?
- 09:00 Parent ruled: #1687 closes with #1690, leaves v0.34. Checked e1e44982: strict xfail already gone (plain test at test_renewal_boundary_cb.py:226). On landing: close #1687, unmilestone, file cleanup issue (renewal_model.py:2791 TODO, DECISIONS row 294). Told parent.
- 09:03 param_cb q on #1690 head = [0, 0.14065382], no warning; both kijima tests pass. Told parent: close #1687 as planned.
- 09:20 B8c #1779 head 2195d0be (contains e1e44982 + dev; own diff = old one but a blank line). FOUND: #1690 test mu_root_at_5e13 fails with numpy 2.4.6/scipy 1.17.1 (py3.11 and 3.13), passes 2.5.3/1.18.1 -> blocker reported to parent, proposed B0 50-digit check. No Fable on record for #1779: starting one.
- 09:16 Parent ruled on mu_root_at_5e13 (50-digit D at both, tol-implied width or code fix; check other ≤1e-8 pins under both lib sets). Sent to B0, unfrozen for this test only.
- 09:25 hourly: dev 0997c7d7. #1690 e1e44982 (blocked, B0 working the precision test), #1782 79cf5625 (B8 working), #1779 2195d0be draft (Fable running), #1803 b18b8d01. B4/B5/B7 idle. Trigger refreshed.
- 09:40 B8 #1782 READY at 79cf5625 (body rewritten). Spot-check: dev contained, no cache/JSON/DeprecationWarning, no 'never worse', DECISIONS rows + 4 pins OK, #1739 row ratification legit (line 629). One fix asked: DECISIONS gap Reason 'Each is as on dev or better.' false. Awaiting new head (docs only).
- 09:37 #1782 new head 7a1b6d2c (DECISIONS 1 line, verified, contains dev, clean). Forwarded to parent for tests+merge. On merge close #1766.
- 09:58 #1690 blocker fixed (test only) at 508651ee (B0 quoted nonexistent d73a2a4f). Verified: precision file 74 passed py3.11/np2.4.6/sp1.17.1; test passes on 3.13/2.5.3. Forwarded to parent; B0 refrozen. JF flat test 56 s under load flagged.
- 09:59 Parent accepted 508651ee; conformance not-slow 33570 passed; JF dev baseline done; JF at head ~1h; helpers A/B running; #1782 tests running. Parent concern: JF flat test 42/56 s vs 60 (dev 32-34). Asked B0 for breakdown of extra integral calls + which can go without moving bounds (analysis only).
- 10:05 B0 JF flat analysis: 25,668->34,518 calls (+34%): far walk +7,063, confirm-root +3,362; nothing guaranteed removable. Forwarded to parent with my view (keep code if -n4 passes; pin call count in v0.34 issue; if fails, ruling).
- 10:06 Parent RULING JF flat: no engine change; if helper B -n4 passes, file v0.34 issue (deterministic call-count guard; draft issues/jf_flat_count.md); if fails, parent decides; release-run time-only failure -> parent first.
- 10:25 hourly: dev 0997c7d7. #1690 508651ee, #1782 7a1b6d2c (parent testing both), #1779 2195d0be (Fable running), #1803 b18b8d01. All clean. Trigger refreshed.
- 10:28 Parent: helper B #1690 rest 16075 passed/2 failed (both pre-existing on dev: private imports 22, ignoring_warnings) + mypy 58 on dev. RULING: B7 hygiene PR into dev now (no allow-list/ignore); #1690 not held for its own +1 private import (_LRPath) and 3 C901 -> B0 follow-up PR right after #1690 merges (pure extraction, snapshot bit-identical); release waits for it. B7 briefed.
- 10:45 mypy: CI lint = py3.12 + requirements_dev; dev 0997c7d7 clean (mypy 2.4.1, np 2.5.5). Parent's 58 = py3.11 old numpy. Proposed to parent: drop mypy from B7 blocking scope, v0.34 issue. B7 told: (a),(b) first, hold (c). B5 plan accepted.
- 10:40 Parent agreed mypy out of B7 scope; filed #1804 (v0.34 mypy pin). B7 told. B0 lint branch bounds/1690-lint c3c270d6 verified. Snapshot: 374 diffs in 17 cases; attributing via cee70406 re-record. Relayed to parent.
- 10:44 B7 hygiene local db1b4fb: private imports 16->0 (not 22), ignoring_warnings 6 calls/4 files->0, mypy py3.11 57->0 (no ignores). Allowed to keep mypy fixes if type-only. Awaiting push; I'll run Fable.
- 10:51 B7: final scope = (a)+(b) + separate type-only commit 97d27e6 (relates #1804), mypy clean py3.11/3.12/3.13. Awaiting push.
- 10:52 B7 scope settled (messages crossed): PR = 05bf952 (a)+(b) only; typing on local fix/1804-typing 97d27e6 for #1804.
- 10:55 B0 #1690 snapshot complete (374 diffs/17 cases; cee70406->e1e44982 moves only 2 far-region cases); body updated; head 508651ee verified. Forwarded to parent as ready pending its JF + helpers A/B.
- 11:25 #1690 MERGED 508651ee -> dev 10e4fb6a. Closed #1687 (comment, milestone removed). Filed #1805 (1687 cleanup), #1806 (JF fit not MLE). Commented #1800 (B≈1e302 nan). Told B5 (#1803 merge dev + reconcile headings), B0 (open lint follow-up), B8c (merge dev into #1779, ready). Asked parent re flat test -n4 result.
- 11:28 Parent: flat test passed -n4 (helper B). Filed #1807 (JF call-count guard, v0.34). JF 2.2x time -> #1797 remeasure.
- 11:26 hourly: dev 10e4fb6a. #1782 7a1b6d2c (parent), #1803 b18b8d01 (B5 merging dev), #1779 2195d0be (B8c merging dev; Fable running), B7 hygiene local, B0 lint follow-up. Trigger refreshed.
- 11:30 Parent: #1782 green at 7a1b6d2c (5227 passed, conf 3732, doctests 136) but dirty after #1690. Told B8 to merge dev 10e4fb6a, keep both sides.
- 11:35 #1803 head 534cbb75 (dev merged, one Known limitations list, moved verbatim, sphinx -W clean). Verified; forwarded to parent.
- 11:37 #1803 MERGED -> dev 8b958b32. Told B8, B8c to merge 8b958b32; B5 idle. (B0/B7 to use latest dev too.)
- 11:45 Fable #1779 (2195d0be): F1 MEDIUM/HIGH: LogNormalAH hf(13.8103, Z=[0,2]) 1e-10 two-sided upper 2.1602 fresh vs 1.2109 after one-sided call (shared nll_seen/psi_kept between sides in _PsiBoundSearch.run); pre-existing but contradicts changelog 'same to the bit in any order'. F2 DECISIONS hf(13) entry wrong; F3 changelog beta claim is #1690's; F4 frechet test non-discriminating; F5 call-order test mostly passes on base; F6 exact_log_jacobian dead. Tests 134 passed py3.11/3.13. Sent to B8c.
- 11:55 F1 reproduced on dev 8b958b32 (pre-existing). Sent findings to B8c (plan for F1 first, fix F2-F6, merge dev 8b958b32) and parent (ruling: fix in #1779 vs v0.34; I recommend option (i) search both sides).
- 11:58 Parent RULING #1779 F1: fix in #1779, option (ii) per-side state (first crossing, not hull); conditions (a) 1.21 genuine first crossing, D<=crit at 2.16 (else stop), (b) pin all orders, (c) #1739-row docs if disconnected, (d) snapshot moves explained. Relayed to B8c.
- 12:02 #1782 head 106cd5b2 (dev 8b958b32 merged; diff vs dev = old diff but a blank line). Forwarded to parent.
- 12:05 #1782 MERGED -> dev 08e04887. Closed #1766 with comment.
- 12:04 B8c #1779 F1 (a) MET: 1.2108671225 first crossing on estimate branch (independent), 2.16 on disconnected narrow branch (#1739 case). Option (ii) implemented: all orders [0.01393393,1.21086712], 100 s. Next (b),F2-F6,(d) snapshot. Parent told.
- 12:10 B8c #1779: (ii) in, (b) pinned (fails on dev), F2-F6 done, (c) docs+DECISIONS row. Told: merge dev 08e04887, push when tests pass (Fable in parallel), (d) band/quantile cases only.
- 12:23 B7: py3.11 doctests 461 passed; unit run hung (workers vanished), requeued with --timeout. Told: -n 4, not both envs concurrently, merge dev 08e04887, _LRPath entry stays for B0.
- 12:25 hourly: dev 08e04887. #1779 GitHub head a1628fd6 (not reported yet), B0 lint branch ce771878, B7 local. Trigger refreshed.
- 12:57 B7 PR #1808 head f64f3459 (contains dev 08e04887, clean, 19 files, no ignore/noqa/allow additions). Fable review started (background).
- 13:17 B8c #1779 head 63407a08 (verified, contains dev 08e04887, clean, draft). Tests 526+930 passed. Fable re-review started. (d) band-only snapshot running (62 cases).
- 13:25 B7: worker 'vanish' was false alarm (grep missed python -u -c); py3.11 recurrent 2992 passed; univariate running. Told #1808 Fable to drop item 5.
- 13:26 hourly: dev 08e04887. #1808 f64f3459 (Fable running), #1779 63407a08 (Fable running, snapshot running), B0 lint ce771878 (pinged). Trigger refreshed.
- 13:28 B0 lint follow-up a1fde6c6 (dev 08e04887 merged, 82 non-JF bit-exact vs 10e4fb6a, JF in 4 chunks, PR ~2-2.5h, C901 clean, _LRPath gone). Told: open PR now; mypy env check (his 46 vs CI 0).
- 13:35 B0 PR #1809 head a1fde6c6 (verified; contains dev; 3 LR files; no noqa). Merges cleanly with #1779 63407a08 (merge-tree). Fable review started. B0 mypy 46 = pandas-stubs + missing hypothesis/bson (note for #1804).
- 13:41 B0: clean requirements_dev mypy 0 on dev and #1809. Commented on #1804 re pandas-stubs.
- 14:26 MAINTAINER wrap-up (97% weekly). Stopped 3 Fable agents; told all children wind down; hourly trigger disabled.
- 14:30 Handoff sent to parent (#1779 63407a08, #1809 a1fde6c6, #1808 f64f3459, release steps). Going idle.
