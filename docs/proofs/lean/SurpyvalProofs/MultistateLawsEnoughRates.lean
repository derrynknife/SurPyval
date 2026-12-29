import SurpyvalProofs.MultistateLawsEnough
import SurpyvalProofs.MultistateLawsFlat

/-!
# Causes with a law each, and windows: when there is a best answer, with rates

Theorem 19 of `docs/proofs/multistate.rst`: a cause that is an Exponential or a Rayleigh alone, also with late entries, and the theorem.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MultistateLaws

open FirstPageLaw FirstPageFamilies FirstPageRows

variable {K : Type*} [Fintype K] [DecidableEq K]

/-- The age in which the hazard of a rate adds up: `x ^ β` after 0. -/
noncomputable def spent (β : ℝ) : EReal → ℝ
  | (x : ℝ) => if 0 < x then x ^ β else 0
  | _ => 0

lemma spent_nonneg (β : ℝ) (l : EReal) : 0 ≤ spent β l := by
  induction l with
  | coe x => change 0 ≤ if 0 < x then x ^ β else 0; split_ifs with h; exacts [(rpow_pos_of_pos h β).le, le_rfl]
  | _ => exact le_rfl

lemma spent_coe (β : ℝ) (x : ℝ) : spent β x = if 0 < x then x ^ β else 0 := rfl

lemma spent_mono {β : ℝ} (hβ : 0 < β) {l r : EReal} (h : l ≤ r) (hr : r < ⊤) : spent β l ≤ spent β r := by
  induction l with
  | bot => exact spent_nonneg β r
  | top => exact absurd hr (not_lt.mpr h)
  | coe x =>
    induction r with
    | bot => exact absurd h (by simp)
    | top => exact absurd hr (lt_irrefl _)
    | coe y =>
      have h := EReal.coe_le_coe_iff.mp h
      rw [spent_coe, spent_coe]
      split_ifs with h1 h2 h2
      · exact rpow_le_rpow h1.le h hβ.le
      · linarith
      · exact (rpow_pos_of_pos h2 β).le
      · exact le_rfl

lemma spent_lt {β : ℝ} (hβ : 0 < β) {l r : EReal} (h : l < r) (hr : r < ⊤) (h0 : start .log < r) : spent β l < spent β r := by
  lift r to ℝ using ⟨hr.ne, ne_bot_of_gt h0⟩
  have h0 : 0 < r := EReal.coe_lt_coe_iff.mp h0
  rw [spent_coe, ite_eq_left h0]
  induction l with
  | bot => exact rpow_pos_of_pos h0 β
  | top => exact absurd h (not_lt.mpr le_top)
  | coe x =>
    rw [spent_coe]
    split_ifs with h1
    · exact rpow_lt_rpow h1.le (EReal.coe_lt_coe_iff.mp h) hβ
    · exact rpow_pos_of_pos h0 β

lemma rate_surv_spent {a β : ℝ} (hβ : 0 < β) {l : EReal} (hl : l < ⊤) :
    surv (scaleDens .log FirstPageMembers.smallest a β) l = exp (-(exp a * spent β l)) := by
  have h := scale_life (c := .log) (L := FirstPageMembers.smallest) (a := a) hβ
  induction l with
  | bot => rw [h.surv_bot]; change 1 = exp (-(exp a * 0)); simp
  | top => exact absurd hl (lt_irrefl _)
  | coe x =>
    rw [spent_coe]
    split_ifs with hx
    · exact rate_surv hβ hx
    · rw [h.surv_start (EReal.coe_le_coe_iff.mpr (not_lt.mp hx))]; simp

lemma rate_dens {a β : ℝ} {x : ℝ} (hx : 0 < x) :
    scaleDens .log FirstPageMembers.smallest a β x = exp a * (β * x ^ β / x) * exp (-(exp a * spent β x)) := by
  have h0 : start .log < (x : EReal) := EReal.coe_lt_coe_iff.mpr hx
  rw [scaleDens_eq h0, spent_coe, ite_eq_left hx, rpow_def_of_pos hx]
  have e : FirstPageMembers.smallest.φ (β * log x + a) = exp (β * log x + a) * exp (-exp (β * log x + a)) := by
    show exp (β * log x + a - exp (β * log x + a)) = _
    rw [sub_eq_add_neg, exp_add]
  simp only [Clock.at, pace]
  rw [e, exp_add, mul_comm β (log x), mul_comm (exp (log x * β)) (exp a)]
  field_simp

section
variable {m : ℕ} {rows : Fin m → Row K} {st : K → EReal} {k : K} {β : ℝ}

/-- What one row alone gives, for the rate `e ^ a`. -/
lemma rate_factor (hβ : 0 < β) {row : Row K} (hr : RowLegal st row) (hst : st k = start .log) :
    ∃ C ≥ 1, ∀ a, 0 ≤ alone (scaleDens .log FirstPageMembers.smallest a β) k row.seen / surv (scaleDens .log FirstPageMembers.smallest a β) row.entry ∧
      alone (scaleDens .log FirstPageMembers.smallest a β) k row.seen / surv (scaleDens .log FirstPageMembers.smallest a β) row.entry
        ≤ C * max 1 (exp a) * exp (-(exp a * (spent β (opened row.seen) - spent β row.entry))) ∧
      (Failed k row → alone (scaleDens .log FirstPageMembers.smallest a β) k row.seen / surv (scaleDens .log FirstPageMembers.smallest a β) row.entry
        ≤ C * exp a) := by
  obtain ⟨en, x, n⟩ := row
  obtain ⟨he, heo, hR⟩ := hr
  change en < ⊤ at he
  change en ≤ opened x at heo
  dsimp only at hR
  have hw : ∀ l r j, x = .within l r j → l ≤ r := fun l r j e => by subst e; exact hR.1.le
  have hl := fun a => scale_life (c := .log) (L := FirstPageMembers.smallest) (a := a) hβ
  have nn := fun a => div_nonneg (alone_nonneg (hl a) k hw) ((hl a).surv_nonneg en)
  have hopen : opened x < ⊤ := by
    cases x with
    | «at» y j => exact EReal.coe_lt_top y
    | running y => exact EReal.coe_lt_top y
    | within l r j => exact hR.1.trans hR.2.2
    | unknown l r => exact hR.1.trans hR.2.1
  have hd : 0 ≤ spent β (opened x) - spent β en := sub_nonneg.mpr (spent_mono hβ heo hopen)
  -- the survival at the opening, given the entry
  have quo : ∀ a, surv (scaleDens .log FirstPageMembers.smallest a β) (opened x) / surv (scaleDens .log FirstPageMembers.smallest a β) en
      = exp (-(exp a * (spent β (opened x) - spent β en))) := fun a => by
    rw [rate_surv_spent hβ hopen, rate_surv_spent hβ he, ← exp_sub]; congr 1; ring
  have le1 : ∀ a, exp (-(exp a * (spent β (opened x) - spent β en))) ≤ 1 := fun a =>
    exp_le_one_iff.mpr (neg_nonpos.mpr (mul_nonneg (exp_pos a).le hd))
  have plain : ∀ {C : ℝ}, 1 ≤ C → ∀ a, exp (-(exp a * (spent β (opened x) - spent β en)))
      ≤ C * max 1 (exp a) * exp (-(exp a * (spent β (opened x) - spent β en))) := fun hC a =>
    le_mul_of_one_le_left (exp_pos _).le (one_le_mul_of_one_le_of_one_le hC (le_max_left _ _))
  -- a unit that did not fail from `k`
  have other : (∀ f, alone f k x = surv f (opened x)) → ¬Failed k ⟨en, x, n⟩ → ∃ C ≥ (1 : ℝ), ∀ a,
      0 ≤ alone (scaleDens .log FirstPageMembers.smallest a β) k x / surv (scaleDens .log FirstPageMembers.smallest a β) en ∧
      alone (scaleDens .log FirstPageMembers.smallest a β) k x / surv (scaleDens .log FirstPageMembers.smallest a β) en
        ≤ C * max 1 (exp a) * exp (-(exp a * (spent β (opened x) - spent β en))) ∧
      (Failed k ⟨en, x, n⟩ → alone (scaleDens .log FirstPageMembers.smallest a β) k x / surv (scaleDens .log FirstPageMembers.smallest a β) en
        ≤ C * exp a) := fun h1 h2 =>
    ⟨1, le_rfl, fun a => ⟨nn a, by rw [h1, quo]; exact plain le_rfl a, fun h => absurd h h2⟩⟩
  cases x with
  | «at» y j =>
    by_cases hj : j = k
    swap
    · exact other (fun f => by simp [alone, opened, hj]) hj
    subst hj
    have hy : 0 < y := EReal.coe_lt_coe_iff.mp (show start .log < (y : EReal) by rw [← hst]; exact hR)
    set B := β * y ^ β / y
    have hB : 0 < B := by have := rpow_pos_of_pos hy β; positivity
    have eq : ∀ a, alone (scaleDens .log FirstPageMembers.smallest a β) j (.at y j) / surv (scaleDens .log FirstPageMembers.smallest a β) en
        = exp a * B * exp (-(exp a * (spent β (opened (.at y j : Seen K)) - spent β en))) := fun a => by
      simp only [alone, ite_true, opened]
      rw [rate_dens hy, rate_surv_spent hβ he, mul_div_assoc, ← exp_sub]; congr 2; ring
    refine ⟨max 1 B, le_max_left _ _, fun a => ⟨nn a, ?_, fun _ => ?_⟩⟩
    · rw [eq]
      refine mul_le_mul_of_nonneg_right ?_ (exp_pos _).le
      rw [mul_comm]; exact mul_le_mul (le_max_right _ _) (le_max_right _ _) (exp_pos a).le (zero_le_one.trans (le_max_left _ _))
    · rw [eq]
      refine (mul_le_of_le_one_right (mul_pos (exp_pos a) hB).le (le1 a)).trans ?_
      rw [mul_comm]; exact mul_le_mul_of_nonneg_right (le_max_right _ _) (exp_pos a).le
  | running y => exact other (fun f => rfl) id
  | within l r j =>
    by_cases hj : j = k
    swap
    · exact other (fun f => by simp [alone, opened, hj]) hj
    subst hj
    have hrs := spent_nonneg β r
    refine ⟨max 1 (spent β r), le_max_left _ _, fun a => ⟨nn a, ?_, fun _ => ?_⟩⟩
    · refine le_trans ?_ (plain (le_max_left _ _) a)
      rw [← quo]
      simp only [alone, ite_true, opened]
      exact div_le_div_of_nonneg_right (sub_le_self _ ((hl a).surv_nonneg r)) ((hl a).surv_nonneg _)
    · simp only [alone, ite_true]
      have h1 : surv (scaleDens .log FirstPageMembers.smallest a β) l - surv (scaleDens .log FirstPageMembers.smallest a β) r
          ≤ surv (scaleDens .log FirstPageMembers.smallest a β) l * (exp a * spent β r) := by
        rw [rate_surv_spent hβ (hR.1.trans hR.2.2), rate_surv_spent hβ hR.2.2]
        have h2 := add_one_le_exp (-(exp a * (spent β r - spent β l)))
        have h3 : exp (-(exp a * spent β r)) = exp (-(exp a * spent β l)) * exp (-(exp a * (spent β r - spent β l))) := by
          rw [← exp_add]; congr 1; ring
        rw [h3, ← mul_one_sub]
        refine mul_le_mul_of_nonneg_left ?_ (exp_pos _).le
        have := mul_nonneg (exp_pos a).le (spent_nonneg β l)
        linarith
      refine (div_le_div_of_nonneg_right h1 ((hl a).surv_nonneg _)).trans ?_
      rw [mul_div_right_comm]
      have h4 := quo a
      simp only [opened] at h4
      rw [h4]
      have h5 := le1 a
      refine (mul_le_of_le_one_left (mul_nonneg (exp_pos a).le hrs) h5).trans ?_
      rw [mul_comm]; exact mul_le_mul_of_nonneg_right (le_max_right _ _) (exp_pos a).le
  | unknown l r => exact other (fun f => rfl) id

/-- An Exponential or a Rayleigh: some row alone knows its unit to have been running for some time after its entry, and there is a failure from `k`. Units may
have entered late. -/
lemma alone_rate (hβ : 0 < β) (hn : ∀ i, 0 < (rows i).n) (hr : ∀ i, RowLegal st (rows i)) (hst : st k = start .log)
    (hrun : ∃ i, (rows i).entry < opened (rows i).seen ∧ start .log < opened (rows i).seen) (hf : ∃ i, Failed k (rows i)) :
    AloneGood rows k .log FirstPageMembers.smallest (rateFamily β) {p | p.2 = β} := by
  choose C hC hfac using fun i => rate_factor (k := k) hβ (hr i) hst
  have hC0 : ∀ i, 0 < C i := fun i => lt_of_lt_of_le one_pos (hC i)
  set d : Fin m → ℝ := fun i => spent β (opened (rows i).seen) - spent β (rows i).entry
  have hopen : ∀ i, opened (rows i).seen < ⊤ := fun i => by
    have hR := (hr i).2.2
    cases e : (rows i).seen with
    | «at» y j => exact EReal.coe_lt_top y
    | running y => exact EReal.coe_lt_top y
    | within l r j => rw [e] at hR; exact hR.1.trans hR.2.2
    | unknown l r => rw [e] at hR; exact hR.1.trans hR.2.1
  have hd : ∀ i, 0 ≤ d i := fun i => sub_nonneg.mpr (spent_mono hβ (hr i).2.1 (hopen i))
  set D := ∑ i, d i * (rows i).n
  have hD : 0 < D := by
    obtain ⟨i, h1, h2⟩ := hrun
    exact Finset.sum_pos' (fun i _ => mul_nonneg (hd i) (hn i).le) ⟨i, Finset.mem_univ i, mul_pos (sub_pos.mpr (spent_lt hβ h1 (hopen i) h2)) (hn i)⟩
  set N := ∑ i, (rows i).n
  set M := ∏ i, C i ^ (rows i).n
  have hM : 0 < M := Finset.prod_pos fun i _ => rpow_pos_of_pos (hC0 i) _
  set A : ℝ → ℝ := fun a => aloneLik rows k (scaleDens .log FirstPageMembers.smallest a β)
  -- what it is at most, for large rates and for small ones
  have hmax : ∀ a, (0 : ℝ) < max 1 (exp a) := fun a => lt_of_lt_of_le one_pos (le_max_left _ _)
  have hpow : ∀ a, ∏ i, (max 1 (exp a)) ^ (rows i).n = (max 1 (exp a)) ^ N := fun a => (rpow_sum_of_pos (hmax a) _ _).symm
  have up1 : ∀ a, A a ≤ M * (max 1 (exp a)) ^ N * exp (-(exp a * D)) := fun a => by
    calc A a ≤ ∏ i, (C i * max 1 (exp a) * exp (-(exp a * d i))) ^ (rows i).n :=
          Finset.prod_le_prod₀ (fun i _ => rpow_nonneg (hfac i a).1 _) fun i _ => rpow_le_rpow (hfac i a).1 (hfac i a).2.1 (hn i).le
      _ = _ := by
          simp only [mul_rpow (mul_pos (hC0 _) (hmax a)).le (exp_pos _).le, mul_rpow (hC0 _).le (hmax a).le, Finset.prod_mul_distrib, hpow, ← exp_mul]
          rw [← exp_sum]
          congr 2
          simp only [D, Finset.mul_sum, ← Finset.sum_neg_distrib]
          exact Finset.sum_congr rfl fun i _ => by ring
  obtain ⟨i₀, h₀⟩ := hf
  have up2 : ∀ a, A a ≤ M * (max 1 (exp a)) ^ N * exp a ^ (rows i₀).n := fun a => by
    have le1 : ∀ i, exp (-(exp a * d i)) ≤ 1 := fun i => exp_le_one_iff.mpr (neg_nonpos.mpr (mul_nonneg (exp_pos a).le (hd i)))
    have h1 : ∀ i, (alone (scaleDens .log FirstPageMembers.smallest a β) k (rows i).seen / surv (scaleDens .log FirstPageMembers.smallest a β) (rows i).entry)
        ^ (rows i).n ≤ (C i * max 1 (exp a)) ^ (rows i).n * if i = i₀ then exp a ^ (rows i₀).n else 1 := fun i => by
      split_ifs with hi
      · subst hi
        rw [← mul_rpow (mul_pos (hC0 i) (hmax a)).le (exp_pos a).le]
        refine rpow_le_rpow (hfac i a).1 (((hfac i a).2.2 h₀).trans ?_) (hn i).le
        rw [mul_right_comm]
        exact le_mul_of_one_le_right (mul_pos (hC0 i) (exp_pos a)).le (le_max_left _ _)
      · rw [mul_one]
        exact rpow_le_rpow (hfac i a).1 ((hfac i a).2.1.trans (mul_le_of_le_one_right (mul_pos (hC0 i) (hmax a)).le (le1 i))) (hn i).le
    refine (Finset.prod_le_prod₀ (fun i _ => rpow_nonneg (hfac i a).1 _) fun i _ => h1 i).trans (le_of_eq ?_)
    rw [Finset.prod_mul_distrib]
    simp only [mul_rpow (hC0 _).le (hmax a).le, Finset.prod_mul_distrib, hpow]
    rw [Finset.prod_ite_eq' Finset.univ i₀ fun _ => exp a ^ (rows i₀).n]
    simp [M]
  have top : Tendsto A atTop (𝓝 0) := by
    have h1 : Tendsto (fun x : ℝ => M * (x ^ N * exp (-D * x))) atTop (𝓝 0) := by
      simpa using (tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero N D hD).const_mul M
    refine squeeze_zero' (Eventually.of_forall fun a => Finset.prod_nonneg fun i _ => rpow_nonneg (hfac i a).1 _) ?_ (h1.comp tendsto_exp_atTop)
    filter_upwards [eventually_ge_atTop 0] with a ha
    refine (up1 a).trans (le_of_eq ?_)
    rw [max_eq_right (one_le_exp ha), Function.comp_apply, mul_assoc]; congr 3; ring
  have bot : Tendsto A atBot (𝓝 0) := by
    have h1 : Tendsto (fun a => M * exp a ^ (rows i₀).n) atBot (𝓝 0) := by
      have := (tendsto_exp_atBot.rpow_const (p := (rows i₀).n) (Or.inr (hn i₀).le)).const_mul M
      rwa [zero_rpow (hn i₀).ne', mul_zero] at this
    refine squeeze_zero' (Eventually.of_forall fun a => Finset.prod_nonneg fun i _ => rpow_nonneg (hfac i a).1 _) ?_ h1
    filter_upwards [eventually_le_atBot 0] with a ha
    refine (up2 a).trans (le_of_eq ?_)
    rw [max_eq_left (exp_le_one_iff.mpr ha), one_rpow, mul_one]
  have hfam : rateFamily β = (fun p : ℝ × ℝ => scaleDens .log FirstPageMembers.smallest p.1 p.2) '' {p | p.2 = β} := by
    ext f
    simp only [rateFamily, mem_ofPred_eq, mem_image]
    exact ⟨fun ⟨a, h⟩ => ⟨(a, β), rfl, h.symm⟩, fun ⟨p, hp, h⟩ => ⟨p.1, by rw [← h, hp]⟩⟩
  refine ⟨fun p (hp : p.2 = β) => hp ▸ hβ, hfam, ⟨(0, β), rfl⟩, ?_, fun v hv => ?_⟩
  · obtain ⟨a₂, h2⟩ := eventually_atTop.mp (top.eventually (gt_mem_nhds one_pos))
    refine ⟨max 1 (M * (max 1 (exp a₂)) ^ N), fun p (hp : p.2 = β) => ?_⟩
    rw [hp]
    rcases le_total a₂ p.1 with h | h
    · exact (h2 _ h).le.trans (le_max_left _ _)
    · refine ((up1 p.1).trans ?_).trans (le_max_right _ _)
      refine (mul_le_of_le_one_right (mul_nonneg hM.le (rpow_nonneg (hmax _).le _))
        (exp_le_one_iff.mpr (neg_nonpos.mpr (mul_pos (exp_pos _) hD).le))).trans (mul_le_mul_of_nonneg_left ?_ hM.le)
      exact rpow_le_rpow (hmax _).le (max_le_max le_rfl (exp_le_exp.mpr h)) (Finset.sum_nonneg fun i _ => (hn i).le)
  · obtain ⟨a₂, h2⟩ := eventually_atTop.mp (top.eventually (gt_mem_nhds hv))
    obtain ⟨a₁, h1⟩ := eventually_atBot.mp (bot.eventually (gt_mem_nhds hv))
    refine ⟨Icc a₁ a₂ ×ˢ {β}, fun p hp => hp.2, isCompact_Icc.prod isCompact_singleton, fun p (hp : p.2 = β) h => ⟨⟨?_, ?_⟩, hp⟩⟩
    · by_contra hc; rw [hp] at h; exact absurd (h1 p.1 (not_le.mp hc).le) (not_lt.mpr h)
    · by_contra hc; rw [hp] at h; exact absurd (h2 p.1 (not_le.mp hc).le) (not_lt.mpr h)

/-- What Theorem 19 asks for each cause `k`, on the clock `c` with the law `L`, and of its family `G`: with a given slope `β`, an Exponential or a Rayleigh (or a
Weibull of any given shape), some row alone knows its unit to have been running for some time after its entry, and there is a failure from `k`. With a slope of its
own, no unit entered after the start, a failure from `k` is at a known age or in a window that opens after the start, and no one age is allowed by every row alone. -/
def Enough (rows : Fin m → Row K) (k : K) (c : Clock) (L : Law) (G : Set (ℝ → ℝ)) : Prop :=
  (∃ β > 0, c = .log ∧ L = FirstPageMembers.smallest ∧ G = rateFamily β ∧
    (∃ i, (rows i).entry < opened (rows i).seen ∧ start .log < opened (rows i).seen) ∧ ∃ i, Failed k (rows i)) ∨
  (G = scaleFamily c L ∧ (∀ i, (rows i).entry ≤ start c) ∧ (∃ i, Dated k (start c) (rows i)) ∧
    ¬∃ t : ℝ, start c < (t : EReal) ∧ ∀ i, AloneAllows k t (rows i))

/-- **Theorem 19** of multistate.rst. Every cause has a law of a location and a slope, on the age or on its log, and some can have a given slope (an Exponential or a
Rayleigh). If the rows alone of every cause are enough (`Enough`), there is a best answer. (Every window has an end. Units may have entered late if all causes have
given slopes.) -/
theorem causes_best_of_alone (hn : ∀ i, 0 < (rows i).n) {c : K → Clock} {L : K → Law} {𝒢 : K → Set (ℝ → ℝ)}
    (hr : ∀ i, RowLegal (fun k => start (c k)) (rows i)) (hen : ∀ k, Enough rows k (c k) (L k) (𝒢 k)) : ∃ f, Best rows (lawsOf 𝒢) f := by
  have hgood : ∀ k, ∃ J, AloneGood rows k (c k) (L k) (𝒢 k) J := fun k => by
    rcases hen k with ⟨β, hβ, e1, e2, e3, h1, h2⟩ | ⟨e, h1, h2, h3⟩
    · rw [e1, e2, e3]
      exact ⟨_, alone_rate hβ hn hr (by simp only [e1]) h1 h2⟩
    · rw [e]
      exact ⟨_, alone_own_slope hn hr rfl h1 h2 h3⟩
  choose J hJ using hgood
  have hsl : Set.pi univ J ⊆ Slopes := fun θ hθ k => (hJ k).slope _ (hθ k (mem_univ k))
  choose θ₀ hθ₀ using fun k => (hJ k).nonempty
  have hθ₀' : θ₀ ∈ Set.pi univ J := fun k _ => hθ₀ k
  have hw : ∀ i l r j, (rows i).seen = .within l r j → l ≤ r := fun i l r j e => by
    have := (hr i).2.2; rw [e] at this; exact this.1.le
  obtain ⟨θ, hθ, hpos, hmax⟩ := exists_best_of_alone (J := J) (f := fun θ => lik rows (lawsAt c L θ))
    (A := fun k p => aloneLik rows k (scaleDens (c k) (L k) p.1 p.2))
    (fun k p hp => Finset.prod_nonneg fun i _ => rpow_nonneg (div_nonneg (alone_nonneg (scale_life ((hJ k).slope p hp)) k (hw i))
      ((scale_life ((hJ k).slope p hp)).surv_nonneg _)) _)
    (fun k => (hJ k).bounded) (fun k => (hJ k).level) (fun θ hθ => lik_le_alone (lawsAt_life (hsl hθ)) hn hr)
    ((lik_lawsAt_continuous hn fun i => (hr i).1).mono hsl) hθ₀' (lik_pos (lawsAt_life (hsl hθ₀')) hr)
  refine ⟨lawsAt c L θ, fun k => ?_, hpos, fun g hg => ?_⟩
  · rw [(hJ k).family]; exact ⟨θ k, hθ k (mem_univ k), rfl⟩
  · have : ∀ k, ∃ p ∈ J k, scaleDens (c k) (L k) p.1 p.2 = g k := fun k => by
      have := hg k; rw [(hJ k).family] at this; exact this
    choose θ' h1 h2 using this
    obtain rfl : lawsAt c L θ' = g := funext h2
    exact hmax θ' fun k _ => h1 k

end

end Surpyval.MultistateLaws

#print axioms Surpyval.MultistateLaws.causes_best_of_alone
