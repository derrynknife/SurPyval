import SurpyvalProofs.GammaBetaGompertzLimitedLevel

/-!
# A Beta with a limited share, where some unit is only known to have failed by 1, or after an age

What `docs/proofs/gamma_beta_gompertz.rst` says of these rows after Theorem 18. 1 is one more age of the rows. Far out a member has gathered at an age, or it has split between 0 and 1: then it has one share at every age inside, and `p` at 1. `endBest` is the page's `S'` (as a likelihood).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzLimited

open GammaDirectLaw GammaBetaGompertzSharper GammaBetaGompertzBetaLaw GammaBetaGompertzBetaOneAge GammaBetaGompertzBetaWays

variable {E : Finset ℝ} {rows : List Row} {a b x y p : ℝ}

open Classical in
/-- The ages of the rows, 1 among them. -/
noncomputable def withEnd (E : Finset ℝ) : Finset ℝ := insert 1 E

lemma mem_withEnd : x ∈ withEnd E ↔ x = 1 ∨ x ∈ E := by unfold withEnd; exact Finset.mem_insert

/-- A row without an exact failure, whose unit, if it failed, did so by an age of `E` or by 1; a unit still running does so at an age of `E`. -/
def KnownEnd (E : Finset ℝ) (row : Row) : Prop := Known (withEnd E) row ∧ ∀ x, row.seen = .running x → x ∈ E

/-- The share `v` at every age inside, and `w` at 1. -/
noncomputable def split (v w x : ℝ) : ℝ := if x = 1 then w else v

/-- `e^{S'}`: the highest likelihood of one share at every age inside, and all of the units by 1. -/
noncomputable def endBest (rows : List Row) : ℝ := sSup {c | ∃ v : ℝ, 0 ≤ v ∧ v ≤ 1 ∧ c = shareChance rows (split v 1)}

lemma surv_end : betaSurv a b 1 = 0 := by
  unfold betaSurv
  refine setIntegral_eq_zero_of_forall_eq_zero fun y hy => ?_
  unfold betaDens ProbabilityTheory.betaPDFReal
  rw [ite_eq_right (fun h => absurd h.2 (not_lt.2 (le_of_lt hy)))]

/-- What is used of the shares of a Beta at the ages, 1 among them. -/
lemma end_fall (ha : 0 < a) (hb : 0 < b) (ins : ∀ x ∈ E, x ∈ Ioo (0 : ℝ) 1) (hx : x = 0 ∨ x ∈ withEnd E) (hy : y ∈ withEnd E) (h : x < y) : betaSurv a b y < betaSurv a b x := by
  have hx' : x = 0 ∨ x ∈ E := hx.imp id fun k => (mem_withEnd.1 k).resolve_left fun e => by
    rcases mem_withEnd.1 hy with j | j
    · linarith
    · have := (ins y j).2; linarith
  rcases mem_withEnd.1 hy with rfl | hy
  · rw [surv_end]
    rcases hx' with rfl | hx
    · rw [surv_one ha hb]; exact one_pos
    · exact surv_pos ha hb (ins x hx)
  · exact GammaBetaGompertzBetaOneAge.surv_falls ha hb (hx'.imp id (ins x)) h

lemma end_between (ha : 0 < a) (hb : 0 < b) (ins : ∀ x ∈ E, x ∈ Ioo (0 : ℝ) 1) (hx : x ∈ withEnd E) : 0 ≤ betaSurv a b x ∧ betaSurv a b x < 1 := by
  have p0 : 0 < x := by rcases mem_withEnd.1 hx with rfl | k; exacts [one_pos, (ins x k).1]
  refine ⟨?_, by have := end_fall ha hb ins (Or.inl rfl) hx p0; rwa [surv_one ha hb] at this⟩
  rcases mem_withEnd.1 hx with rfl | k
  · rw [surv_end]
  · exact (surv_pos ha hb (ins x k)).le

lemma end_rises (hp : p ∈ Ioc (0 : ℝ) 1) (ha : 0 < a) (hb : 0 < b) (ins : ∀ x ∈ E, x ∈ Ioo (0 : ℝ) 1) : Rises (withEnd E) fun x => p * (1 - betaSurv a b x) := by
  refine ⟨fun x hx => ?_, fun x hx y hy h => ?_⟩
  · obtain ⟨b1, b2⟩ := end_between ha hb ins hx
    exact ⟨mul_nonneg hp.1.le (by linarith), by nlinarith [hp.2, hp.1]⟩
  · refine mul_le_mul_of_nonneg_left ?_ hp.1.le
    rcases eq_or_lt_of_le h with e | e
    · rw [e]
    · linarith [end_fall ha hb ins (Or.inr hx) hy e]

/-- The likelihood of a member is that of its shares. -/
lemma end_lik (h : ∀ row ∈ rows, KnownEnd E row) (ins : ∀ x ∈ E, x ∈ Ioo (0 : ℝ) 1) (hp : p ∈ Ioc (0 : ℝ) 1) (ha : 0 < a) (hb : 0 < b) (d : ℝ → ℝ) : exp (limLik rows p d (betaSurv a b)) = shareChance rows fun x => p * (1 - betaSurv a b x) := by
  have s1 := surv_one ha hb
  have s0 : limSurv p (betaSurv a b) 0 = 1 := by unfold limSurv; rw [s1]; ring
  unfold limLik
  rw [lawLogLik_whole (fun row hr => (h row hr).1.1) s0]
  unfold shareChance
  induction rows with
  | nil => simp
  | cons row R ih =>
    simp only [List.map_cons, List.sum_cons, List.prod_cons]
    rw [exp_add, ih fun q hq => h q (by simp [hq])]
    congr 1
    have hk := h row (by simp)
    have same : lawSeen (limDens p d) (limSurv p (betaSurv a b)) row = rowShare (fun x => p * (1 - betaSurv a b x)) row ∧ 0 < rowShare (fun x => p * (1 - betaSurv a b x)) row := by
      obtain ⟨seen, l, r, n⟩ := row
      obtain ⟨⟨⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, -⟩, hk⟩, hrun⟩ := hk
      cases seen with
      | failedAt x => exact absurd hk id
      | running x =>
        refine ⟨rfl, ?_⟩
        change 0 < 1 - p * (1 - betaSurv a b x)
        have := surv_pos ha hb (ins x (hrun x rfl)); have := (end_between ha hb ins hk).2; nlinarith [hp.1, hp.2]
      | failedBy x =>
        refine ⟨?_, mul_pos hp.1 (by linarith [(end_between ha hb ins hk).2])⟩
        change limSurv p (betaSurv a b) 0 - limSurv p (betaSurv a b) x = p * (1 - betaSurv a b x)
        rw [s0]; unfold limSurv; ring
      | failedBetween c d =>
        obtain ⟨hc, hd⟩ := hk
        have fl := end_fall ha hb ins hc hd hl.2.1
        have e : limSurv p (betaSurv a b) c - limSurv p (betaSurv a b) d = p * (1 - betaSurv a b d) - if c = 0 then 0 else p * (1 - betaSurv a b c) := by
          unfold limSurv
          split_ifs with z
          · rw [z, s1]; ring
          · ring
        refine ⟨e, ?_⟩
        change 0 < p * (1 - betaSurv a b d) - if c = 0 then 0 else p * (1 - betaSurv a b c)
        rw [← e]; unfold limSurv
        have := mul_pos hp.1 (sub_pos.2 fl); linarith
    rw [same.1, mul_comm, exp_mul, exp_log same.2]

/-- A likelihood of shares that move without jumps does so too. -/
lemma chance_cont {Q : Type*} [TopologicalSpace Q] {A : Set Q} {G : Q → ℝ → ℝ} (h : ∀ row ∈ rows, Known E row) (one : ∀ x ∈ E, ContinuousOn (fun q => G q x) A) : ContinuousOn (fun q => shareChance rows (G q)) A := by
  unfold shareChance
  induction rows with
  | nil => simpa using continuousOn_const
  | cons row R ih =>
    simp only [List.map_cons, List.prod_cons]
    refine ContinuousOn.mul ?_ (ih fun q hq => h q (by simp [hq]))
    have hk := h row (by simp)
    have n0 := hk.1.1.1
    refine ContinuousOn.rpow_const ?_ fun _ _ => Or.inr n0.le
    obtain ⟨seen, l, r, n⟩ := row
    obtain ⟨-, hk⟩ := hk
    cases seen with
    | failedAt x => exact absurd hk id
    | running x => exact continuousOn_const.sub (one x hk)
    | failedBy x => exact one x hk
    | failedBetween c d =>
      obtain ⟨hc, hd⟩ := hk
      by_cases e : c = 0
      · have : (fun q => rowShare (G q) ⟨.failedBetween c d, l, r, n⟩) = fun q => G q d := by funext q; simp [rowShare, e]
        rw [this]; exact one d hd
      · have : (fun q => rowShare (G q) ⟨.failedBetween c d, l, r, n⟩) = fun q => G q d - G q c := by funext q; simp [rowShare, e]
        rw [this]; exact (one d hd).sub (one c (hc.resolve_left e))

lemma split_rises {v w : ℝ} (h0 : 0 ≤ v) (hvw : v ≤ w) (h1 : w ≤ 1) (ins : ∀ x ∈ E, x ∈ Ioo (0 : ℝ) 1) : Rises (withEnd E) (split v w) := by
  refine ⟨fun x _ => by unfold split; split_ifs <;> constructor <;> linarith, fun x hx y hy h => ?_⟩
  unfold split
  split_ifs with i j j
  · exact le_rfl
  · have := (ins y ((mem_withEnd.1 hy).resolve_left j)).2; linarith
  · exact hvw
  · exact le_rfl

/-- With one share inside, no row is less likely when all of the units fail by 1. -/
lemma split_le {v w : ℝ} (h : ∀ row ∈ rows, KnownEnd E row) (ins : ∀ x ∈ E, x ∈ Ioo (0 : ℝ) 1) (h0 : 0 ≤ v) (hvw : v ≤ w) (h1 : w ≤ 1) : shareChance rows (split v w) ≤ endBest rows := by
  have r1 := split_rises h0 (hvw.trans h1) le_rfl ins
  have r2 := split_rises h0 hvw h1 ins
  have le : shareChance rows (split v w) ≤ shareChance rows (split v 1) := by
    unfold shareChance
    refine List.prod_map_le_prod_map₀ _ _ (fun row hr => rpow_nonneg (rowShare_in (h row hr).1 r2).1 _) fun row hr => rpow_le_rpow (rowShare_in (h row hr).1 r2).1 ?_ (h row hr).1.1.1.1.le
    have k := h row hr
    obtain ⟨seen, l, r, n⟩ := row
    obtain ⟨⟨⟨⟨-, -, hl⟩, -, -⟩, hk⟩, hrun⟩ := k
    have up : ∀ y, split v w y ≤ split v 1 y := fun y => by unfold split; split_ifs <;> linarith
    have at_in : ∀ y ∈ E, split v w y = split v 1 y := fun y hy => by unfold split; rw [ite_eq_right (ins y hy).2.ne, ite_eq_right (ins y hy).2.ne]
    cases seen with
    | failedAt x => exact absurd hk id
    | running x => change 1 - split v w x ≤ 1 - split v 1 x; rw [at_in x (hrun x rfl)]
    | failedBy x => exact up x
    | failedBetween c d =>
      obtain ⟨hc, hd⟩ := hk
      change (split v w d - if c = 0 then 0 else split v w c) ≤ split v 1 d - if c = 0 then 0 else split v 1 c
      split_ifs with z
      · linarith [up d]
      · have cE : c ∈ E := (mem_withEnd.1 (hc.resolve_left z)).resolve_left fun e => by
          have lt := hl.2.1
          rcases mem_withEnd.1 hd with j | j
          · linarith
          · have := (ins d j).2; linarith
        rw [at_in c cE]; linarith [up d]
  refine le.trans (le_csSup ⟨1, ?_⟩ ⟨v, h0, hvw.trans h1, rfl⟩)
  rintro c ⟨u, u0, u1, rfl⟩
  exact (unit_share (fun row hr => (h row hr).1) (split_rises u0 u1 le_rfl ins)).2

/-- A function without jumps that is little above `e` at most outside closed and bounded sets has a highest value if it reaches `e`. -/
lemma top_of_level {α : Type*} [TopologicalSpace α] {f : α → ℝ} {U : Set α} {e : ℝ} (cont : ContinuousOn f U) (ways : ∀ c, e < c → ∃ K ⊆ U, IsCompact K ∧ ∀ m ∈ U, m ∉ K → f m < c) (some_at : ∃ m ∈ U, e ≤ f m) : ∃ m ∈ U, ∀ m' ∈ U, f m' ≤ f m := by
  obtain ⟨m, hm, k⟩ := some_at
  by_cases q : ∃ m ∈ U, e < f m
  · obtain ⟨m₀, hm₀, k₀⟩ := q
    obtain ⟨K, hK, cK, low⟩ := ways _ k₀
    have i : m₀ ∈ K := by by_contra hn; exact absurd (low m₀ hm₀ hn) (lt_irrefl _)
    obtain ⟨v, hv, top⟩ := cK.exists_isMaxOn ⟨m₀, i⟩ (cont.mono hK)
    refine ⟨v, hK hv, fun w hw => ?_⟩
    by_cases j : w ∈ K
    · exact top j
    · exact (low w hw j).le.trans (top i)
  · push Not at q
    exact ⟨m, hm, fun m' hm' => (q m' hm').trans k⟩

/-- Far out, no member is much above the better of the two. -/
lemma end_leave (h : ∀ row ∈ rows, KnownEnd E row) (ins : ∀ x ∈ E, x ∈ Ioo (0 : ℝ) 1) {c : ℝ} (hc : max (stepBest rows (withEnd E)) (endBest rows) < c) : ∃ K ⊆ Ioc (0 : ℝ) 1 ×ˢ Both, IsCompact K ∧ ∀ q ∈ Ioc (0 : ℝ) 1 ×ˢ Both, q ∉ K → (shareChance rows fun x => q.1 * (1 - betaSurv q.2.1 q.2.2 x)) < c := by
  have hk := fun row hr => (h row hr).1
  obtain ⟨ε, hε, close⟩ := share_close hk (sub_pos.2 hc)
  have m1 : (1 : ℝ) ∈ withEnd E := mem_withEnd.2 (Or.inl rfl)
  obtain ⟨K, hK, cK, out⟩ : ∃ K ⊆ Both, IsCompact K ∧ ∀ m ∈ Both, m ∉ K → (∃ t ∈ E, (∀ x ∈ E, x < t → 1 - betaSurv m.1 m.2 x ≤ ε) ∧ ∀ x ∈ E, t < x → betaSurv m.1 m.2 x ≤ ε) ∨ ∀ x ∈ E, ∀ y ∈ E, |betaSurv m.1 m.2 x - betaSurv m.1 m.2 y| ≤ ε := by
    rcases E.eq_empty_or_nonempty with rfl | ne
    · exact ⟨∅, empty_subset _, isCompact_empty, fun m _ _ => Or.inr fun x hx => by simp at hx⟩
    · exact (beta_limited ne ins).leaves ε hε
  refine ⟨Icc ε 1 ×ˢ K, prod_mono (fun x hx => ⟨hε.trans_le hx.1, hx.2⟩) hK, isCompact_Icc.prod cK, ?_⟩
  rintro ⟨p, m⟩ ⟨hp, hm⟩ hq
  have hp : p ∈ Ioc (0 : ℝ) 1 := hp
  have hm : m ∈ Both := hm
  have R := end_rises hp hm.1 hm.2 ins
  have near : ∀ {G : ℝ → ℝ}, Rises (withEnd E) G → shareChance rows G ≤ max (stepBest rows (withEnd E)) (endBest rows) → (∀ x ∈ withEnd E, |p * (1 - betaSurv m.1 m.2 x) - G x| ≤ ε) → (shareChance rows fun x => p * (1 - betaSurv m.1 m.2 x)) < c := fun r le near => by
    have a := (abs_lt.1 (close _ _ R r near)).2
    linarith
  have at1 : p * (1 - betaSurv m.1 m.2 1) = p := by rw [surv_end]; ring
  have small : ∀ x ∈ withEnd E, ∀ s, 0 ≤ s → s ≤ ε → p * s ≤ ε := fun x _ s s0 s1 => (mul_le_of_le_one_left s0 hp.2).trans s1
  by_cases k : p < ε
  · refine near (step_rises (t := 1) le_rfl le_rfl zero_le_one) ((step_le hk m1 le_rfl le_rfl zero_le_one).trans (le_max_left _ _)) fun x hx => ?_
    have z : step 1 0 0 x = 0 := by unfold step; split_ifs <;> rfl
    have b := R.1 x hx
    simp only at b
    rw [z, sub_zero, abs_of_nonneg b.1]
    have := (end_between hm.1 hm.2 ins hx).1
    nlinarith [hp.1]
  · have mK : m ∉ K := fun j => hq ⟨⟨not_lt.1 k, hp.2⟩, j⟩
    rcases out m hm mK with ⟨t, ht, before, after⟩ | flat
    · have ht' : t ∈ withEnd E := mem_withEnd.2 (Or.inr ht)
      have bt := R.1 t ht'
      simp only at bt
      have vp : p * (1 - betaSurv m.1 m.2 t) ≤ p := by nlinarith [hp.1, (end_between hm.1 hm.2 ins ht').1]
      refine near (step_rises (t := t) bt.1 vp hp.2) ((step_le hk ht' bt.1 vp hp.2).trans (le_max_left _ _)) fun x hx => ?_
      unfold step
      obtain ⟨b1, b2⟩ := end_between hm.1 hm.2 ins hx
      rcases lt_trichotomy x t with q | q | q
      · have xE : x ∈ E := (mem_withEnd.1 hx).resolve_left fun e => by have := (ins t ht).2; linarith
        rw [ite_eq_left q, sub_zero, abs_of_nonneg (R.1 x hx).1]
        exact small x hx _ (by linarith) (before x xE q)
      · subst q; rw [ite_eq_right (lt_irrefl _), ite_eq_left rfl, sub_self, abs_zero]; exact hε.le
      · rw [ite_eq_right (not_lt.2 q.le), ite_eq_right q.ne', show p * (1 - betaSurv m.1 m.2 x) - p = -(p * betaSurv m.1 m.2 x) by ring, abs_neg, abs_of_nonneg (mul_nonneg hp.1.le b1)]
        refine small x hx _ b1 ?_
        rcases mem_withEnd.1 hx with rfl | xE
        · rw [surv_end]; exact hε.le
        · exact after x xE q
    · rcases E.eq_empty_or_nonempty with e | ⟨t, ht⟩
      · refine near (step_rises (t := 1) hp.1.le le_rfl hp.2) ((step_le hk m1 hp.1.le le_rfl hp.2).trans (le_max_left _ _)) fun x hx => ?_
        have x1 : x = 1 := (mem_withEnd.1 hx).resolve_right (by rw [e]; simp)
        rw [x1, at1]; unfold step; rw [ite_eq_right (lt_irrefl _), ite_eq_left rfl, sub_self, abs_zero]; exact hε.le
      · have ht' : t ∈ withEnd E := mem_withEnd.2 (Or.inr ht)
        have bt := R.1 t ht'
        simp only at bt
        have vp : p * (1 - betaSurv m.1 m.2 t) ≤ p := by nlinarith [hp.1, (end_between hm.1 hm.2 ins ht').1]
        refine near (split_rises bt.1 vp hp.2 ins) ((split_le h ins bt.1 vp hp.2).trans (le_max_right _ _)) fun x hx => ?_
        unfold split
        rcases mem_withEnd.1 hx with rfl | xE
        · rw [ite_eq_left rfl, at1, sub_self, abs_zero]; exact hε.le
        · rw [ite_eq_right (ins x xE).2.ne, show p * (1 - betaSurv m.1 m.2 x) - p * (1 - betaSurv m.1 m.2 t) = p * (betaSurv m.1 m.2 t - betaSurv m.1 m.2 x) by ring, abs_mul, abs_of_pos hp.1]
          exact small x hx _ (abs_nonneg _) (flat t ht x xE)

/-- **After Theorem 18** of gamma_beta_gompertz.rst. A Beta with a limited share, no failed row an exact failure, and rows whose units are only known to have failed by 1, or after an age: `E` are the ages of the rows between 0 and 1. If some member is at least level with the best step (1 is one of the ages) and with the best of one share at every age inside, there is a best answer. -/
theorem beta_limited_to_end (ins : ∀ x ∈ E, x ∈ Ioo (0 : ℝ) 1) (h : ∀ row ∈ rows, KnownEnd E row)
    (some_above : ∃ p ∈ Ioc (0 : ℝ) 1, ∃ v ∈ Both, stepBest rows (withEnd E) ≤ exp (limLik rows p (betaDens v.1 v.2) (betaSurv v.1 v.2)) ∧ endBest rows ≤ exp (limLik rows p (betaDens v.1 v.2) (betaSurv v.1 v.2))) :
    ∃ p ∈ Ioc (0 : ℝ) 1, ∃ v ∈ Both, ∀ p' ∈ Ioc (0 : ℝ) 1, ∀ v' ∈ Both, limLik rows p' (betaDens v'.1 v'.2) (betaSurv v'.1 v'.2) ≤ limLik rows p (betaDens v.1 v.2) (betaSurv v.1 v.2) := by
  have hk := fun row hr => (h row hr).1
  have e : ∀ p ∈ Ioc (0 : ℝ) 1, ∀ v ∈ Both, exp (limLik rows p (betaDens v.1 v.2) (betaSurv v.1 v.2)) = shareChance rows fun x => p * (1 - betaSurv v.1 v.2 x) := fun p hp v hv => end_lik h ins hp hv.1 hv.2 _
  have cont : ContinuousOn (fun q : ℝ × (ℝ × ℝ) => shareChance rows fun x => q.1 * (1 - betaSurv q.2.1 q.2.2 x)) (Ioc (0 : ℝ) 1 ×ˢ Both) := by
    refine chance_cont hk fun x hx => continuousOn_fst.mul (continuousOn_const.sub ?_)
    rcases mem_withEnd.1 hx with rfl | xE
    · exact continuousOn_const.congr fun q _ => surv_end (a := q.2.1) (b := q.2.2)
    · exact (surv_cont (ins x xE)).comp continuousOn_snd fun q hq => hq.2
  obtain ⟨p, hp, v, hv, l1, l2⟩ := some_above
  rw [e p hp v hv] at l1 l2
  have best : ∃ q ∈ Ioc (0 : ℝ) 1 ×ˢ Both, ∀ q' ∈ Ioc (0 : ℝ) 1 ×ˢ Both, (shareChance rows fun x => q'.1 * (1 - betaSurv q'.2.1 q'.2.2 x)) ≤ shareChance rows fun x => q.1 * (1 - betaSurv q.2.1 q.2.2 x) := by
    generalize hf : (fun q : ℝ × (ℝ × ℝ) => shareChance rows fun x => q.1 * (1 - betaSurv q.2.1 q.2.2 x)) = f at cont
    have hf' : ∀ q, (shareChance rows fun x => q.1 * (1 - betaSurv q.2.1 q.2.2 x)) = f q := fun q => congrFun hf q
    have ways : ∀ c, max (stepBest rows (withEnd E)) (endBest rows) < c → ∃ K ⊆ Ioc (0 : ℝ) 1 ×ˢ Both, IsCompact K ∧ ∀ q ∈ Ioc (0 : ℝ) 1 ×ˢ Both, q ∉ K → f q < c := fun c hc => by
      obtain ⟨K, k1, k2, k3⟩ := end_leave h ins hc
      exact ⟨K, k1, k2, fun q hq hn => hf' q ▸ k3 q hq hn⟩
    have m := max_le l1 l2
    rw [hf' (p, v)] at m
    obtain ⟨q, hq, top⟩ := top_of_level cont ways ⟨(p, v), ⟨hp, hv⟩, m⟩
    exact ⟨q, hq, fun q' h' => by rw [hf' q', hf' q]; exact top q' h'⟩
  obtain ⟨⟨p₀, v₀⟩, hq, top⟩ := best
  refine ⟨p₀, hq.1, v₀, hq.2, fun p' h1 v' h2 => exp_le_exp.1 ?_⟩
  rw [e p' h1 v' h2, e p₀ hq.1 v₀ hq.2]
  exact top (p', v') ⟨h1, h2⟩

end Surpyval.GammaBetaGompertzLimited

#print axioms Surpyval.GammaBetaGompertzLimited.beta_limited_to_end
