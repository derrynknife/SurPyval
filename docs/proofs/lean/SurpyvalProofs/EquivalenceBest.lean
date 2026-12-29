import Mathlib
import SurpyvalProofs.EquivalenceNone

/-!
# Two clocks: exactly when there is a best answer

`docs/proofs/equivalence_ageing.rst`, Theorem 1 with its Corollary, Theorem 2, Theorem 9 and the first part of Proposition 1.
-/

open Real Set Filter Topology

namespace Surpyval.EquivalenceBest

open Surpyval.DirectSpacingsLaw Surpyval.EquivalenceModel Surpyval.EquivalenceExists Surpyval.EquivalenceNone

variable {K : Law} {ι : Type*} [Fintype ι] {D : Data ι}

/-! ## The three conditions -/

/-- The age for a rate `k` between the clocks. -/
def clock (k : ℝ) (r : ℝ × ℝ) : ℝ := r.1 + k * r.2

/-- 1. *There is no `t` from 0 to 1, the ends included, with one combined age*: no age above 0 that is in the closed range of every row. -/
def NoOneAge (D : Data ι) : Prop := ¬∃ t ∈ Icc (0 : ℝ) 1, ∃ T, 0 < T ∧ ∀ i, Suits t T (D.row i)

/-- 2. *It is not so that all exact failures, all units running and all starts of intervals read 0 on one and the same clock.* -/
def NotOneClock (D : Data ι) : Prop := ¬(∀ i r, Reached r (D.row i) → r.1 = 0) ∧ ¬∀ i r, Reached r (D.row i) → r.2 = 0

/-- Neither clock reads 0 on every row. (Data whose units all use the clocks at one rate are refused before this.) -/
def BothUsed (D : Data ι) : Prop := (∃ i r, (Reached r (D.row i) ∨ Gone r (D.row i)) ∧ 0 < r.1) ∧ ∃ i r, (Reached r (D.row i) ∨ Gone r (D.row i)) ∧ 0 < r.2

lemma reached_used (hD : D.Legal) {i : ι} {r : ℝ × ℝ} (h : Reached r (D.row i)) : Used r := by
  have hr := hD.rows i
  cases hrow : D.row i with
  | failedAt x => rw [hrow] at h hr; obtain rfl : x = r := h; exact hr
  | running x => rw [hrow] at h hr; obtain rfl : x = r := h; exact hr
  | failedBy x => rw [hrow] at h; exact h.elim
  | failedBetween l x => rw [hrow] at h hr; obtain rfl : l = r := h; exact hr.1

lemma not_at_zero (hD : D.Legal) (h : NotOneClock D) : NotAtZero D := by
  obtain ⟨h1, h2⟩ := h
  push Not at h1 h2
  rintro t (rfl | rfl)
  · obtain ⟨i, r, hr, h0⟩ := h1
    exact ⟨i, r, hr, by have := (reached_used hD hr).1; simp only [age]; have : 0 < r.1 := lt_of_le_of_ne this (Ne.symm h0); linarith⟩
  · obtain ⟨i, r, hr, h0⟩ := h2
    exact ⟨i, r, hr, by have := (reached_used hD hr).2.1; simp only [age]; have : 0 < r.2 := lt_of_le_of_ne this (Ne.symm h0); linarith⟩

lemma lik_nonneg (hD : D.Legal) {t a b : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) (hb : 0 < b) : 0 ≤ D.lik K (age t) a b :=
  Finset.prod_nonneg fun i _ => rpow_nonneg (term_nonneg (hD.rows i) ht hb) _

/-- Between the ends no likelihood is 0. -/
lemma lik_pos (hD : D.Legal) {t a b : ℝ} (ht : t ∈ Ioo (0 : ℝ) 1) (hb : 0 < b) : 0 < D.lik K (age t) a b := by
  refine Finset.prod_pos fun i _ => rpow_pos_of_pos ?_ _
  have hr := hD.rows i
  cases hrow : D.row i with
  | failedAt x => rw [hrow] at hr; simp only [Row.term, dens, ite_eq_left (age_pos ht hr)]; exact mul_pos hb (K.phi_pos _)
  | running x => simp only [Row.term]; linarith [cdf_lt_one (K := K) a b (age t x)]
  | failedBy x => rw [hrow] at hr; simp only [Row.term, cdf, ite_eq_left (age_pos ht hr)]; exact K.F_pos _
  | failedBetween l x =>
    rw [hrow] at hr
    obtain ⟨u, h1, h2, h3⟩ := hr
    have a1 : 0 < 1 - t := by linarith [ht.2]
    have hlt : age t l < age t x := by
      unfold age
      rcases lt_of_legal h1 h2 h3 with h | h
      · have := mul_lt_mul_of_pos_left h a1; have := mul_le_mul_of_nonneg_left h2 ht.1.le; linarith
      · have := mul_lt_mul_of_pos_left h ht.1; have := mul_le_mul_of_nonneg_left h1 a1.le; linarith
    have hl := age_pos ht u
    simp only [Row.term, cdf, ite_eq_left hl, ite_eq_left (hl.trans hlt)]
    exact K.range_pos (by have := mul_lt_mul_of_pos_left (log_lt_log hl hlt) hb; linarith)

/-! ## By the share, with a factor that depends on the share alone -/

/-- There is a best answer among the shares below 1, the places, and the shapes above 0 in `B`. -/
def BestBelow (K : Law) (D : Data ι) (G : ℝ → ℝ) (B : Set ℝ) : Prop :=
  ∃ t ∈ Ico (0 : ℝ) 1, ∃ a, ∃ b ∈ B, 0 < b ∧ ∀ t' ∈ Ico (0 : ℝ) 1, ∀ a', ∀ b' ∈ B, 0 < b' → G t' * D.lik K (age t') a' b' ≤ G t * D.lik K (age t) a b

/-- 3. Some share below 1 does at least as well as the highest at `t = 1`. -/
def AsGoodBelow (K : Law) (D : Data ι) (G : ℝ → ℝ) (B : Set ℝ) : Prop :=
  ∃ t ∈ Ico (0 : ℝ) 1, ∃ a, ∃ b ∈ B, 0 < b ∧ ∀ a', ∀ b' ∈ B, 0 < b' → G 1 * D.lik K (age 1) a' b' ≤ G t * D.lik K (age t) a b

variable {G : ℝ → ℝ} {B : Set ℝ}

lemma best_enough (hD : D.Legal) (hz : NotAtZero D) {e : ι} {r : ℝ × ℝ} (he : D.row e = .failedAt r) (hB : IsClosed B) (hB1 : ∃ b ∈ B, 0 < b)
    (hh : BddAbove B ∨ NoOneAge D) (hG : ContinuousOn G (Icc 0 1)) (hG0 : ∀ t ∈ Icc (0 : ℝ) 1, 0 < G t) (h3 : AsGoodBelow K D G B) : BestBelow K D G B := by
  obtain ⟨t, ht, a, b, hbB, hb, -, hmax⟩ := highest_reached (K := K) hD hz he hB hB1 (hh.imp id fun h t ht T hT hs => h ⟨t, ht, T, hT, hs⟩) hG hG0
  have all : ∀ t' ∈ Ico (0 : ℝ) 1, ∀ a', ∀ b' ∈ B, 0 < b' → G t' * D.lik K (age t') a' b' ≤ G t * D.lik K (age t) a b := fun t' ht' => hmax t' ⟨ht'.1, ht'.2.le⟩
  rcases ht.2.eq_or_lt with h1 | h1
  · subst h1
    obtain ⟨s, hs, a', b', hbB', hb', hle⟩ := h3
    exact ⟨s, hs, a', b', hbB', hb', fun t' ht' a'' b'' h h' => (all t' ht' a'' b'' h h').trans (hle a b hbB hb)⟩
  · exact ⟨t, ⟨ht.1, h1⟩, a, b, hbB, hb, all⟩

/-- The third condition is needed: the values at `t = 1` are limits of others. -/
lemma needs_three (hD : D.Legal) (hG : ContinuousOn G (Icc 0 1)) (h : BestBelow K D G B) : AsGoodBelow K D G B := by
  obtain ⟨t, ht, a, b, hbB, hb, hmax⟩ := h
  refine ⟨t, ht, a, b, hbB, hb, fun a' b' hbB' hb' => ?_⟩
  have c1 : ContinuousWithinAt (fun s : ℝ => G s * D.lik K (age s) a' b') (Icc 0 1) 1 := by
    refine (hG 1 ⟨zero_le_one, le_rfl⟩).mul ?_
    have c2 : ContinuousWithinAt (fun p : ℝ × ℝ × ℝ => D.lik K (age p.1) p.2.1 p.2.2) Box (1, a', b') := cont_lik hD (1, a', b') ⟨⟨zero_le_one, le_rfl⟩, mem_univ _, hb'⟩
    have c4 : ContinuousWithinAt (fun s : ℝ => (s, a', b')) (Icc 0 1) 1 := by fun_prop
    have c5 : MapsTo (fun s : ℝ => (s, a', b')) (Icc 0 1) Box := fun s hs => ⟨hs, mem_univ _, hb'⟩
    exact ContinuousWithinAt.comp (g := fun p : ℝ × ℝ × ℝ => D.lik K (age p.1) p.2.1 p.2.2) (f := fun s : ℝ => (s, a', b')) (x := 1) c2 c4 c5
  have c3 : Tendsto (fun s : ℝ => G s * D.lik K (age s) a' b') (𝓝[<] 1) (𝓝 (G 1 * D.lik K (age 1) a' b')) :=
    c1.tendsto.mono_left (nhdsWithin_le_of_mem (by
      filter_upwards [Ioo_mem_nhdsLT (by norm_num : (0 : ℝ) < 1)] with s hs using ⟨hs.1.le, hs.2.le⟩))
  refine le_of_tendsto c3 ?_
  filter_upwards [Ioo_mem_nhdsLT (by norm_num : (0 : ℝ) < 1)] with s hs using hmax s ⟨hs.1.le, hs.2⟩ a' b' hbB' hb'

/-- The first is needed where all shapes are in. -/
lemma needs_one (hD : D.Legal) {e : ι} {r : ℝ × ℝ} (he : D.row e = .failedAt r) (hG : ContinuousOn G (Icc 0 1)) (hG0 : ∀ t ∈ Icc (0 : ℝ) 1, 0 < G t) (h : BestBelow K D G univ) : NoOneAge D := by
  rintro ⟨s, hs, T, hT, hall⟩
  obtain ⟨t, ht, a, b, -, hb, hmax⟩ := h
  obtain ⟨g, hg, hgG⟩ : ∃ g, 0 < g ∧ ∀ t ∈ Icc (0 : ℝ) 1, g ≤ G t := by
    obtain ⟨u, hu, hmin⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.2 zero_le_one) hG
    exact ⟨G u, hG0 u hu, fun v hv => hmin hv⟩
  obtain ⟨t', ht', a', b', hb', hlt⟩ := no_limit_with_one_age (K := K) hD he hs hT hall (G t * D.lik K (age t) a b / g)
  have h1 := hmax t' ⟨ht'.1.le, ht'.2⟩ a' b' (mem_univ _) hb'
  have h2 := hgG t' ⟨ht'.1.le, ht'.2.le⟩
  rw [div_lt_iff₀ hg] at hlt
  have h3 := lik_nonneg (K := K) hD (a := a') ⟨ht'.1.le, ht'.2.le⟩ hb'
  nlinarith

/-- The second is needed for two clocks (without a factor). -/
lemma needs_two (hD : D.Legal) {e : ι} {r : ℝ × ℝ} (he : D.row e = .failedAt r) (hu : BothUsed D) (h : BestBelow K D (fun _ => 1) B) : NotOneClock D := by
  obtain ⟨t, ht, a, b, hbB, hb, hmax⟩ := h
  simp only [one_mul] at hmax
  have hmid : (1 / 2 : ℝ) ∈ Ioo (0 : ℝ) 1 := by norm_num
  have hL : 0 < D.lik K (age t) a b := (lik_pos hD hmid hb).trans_le (hmax (1 / 2) ⟨hmid.1.le, hmid.2⟩ a b hbB hb)
  constructor
  · -- the first clock, with the clocks exchanged
    intro h1
    have g1 : ∀ i x, Reached x (D.swap.row i) → x.2 = 0 := fun i x hx => by
      refine h1 i x.swap ?_
      simp only [Data.swap] at hx
      cases hrow : D.row i <;> rw [hrow] at hx <;> simp only [Row.swap, Reached] at hx ⊢ <;> first | exact hx | (rw [← hx, Prod.swap_swap])
    have g2 : ∃ i x, Gone x (D.swap.row i) ∧ 0 < x.2 := by
      obtain ⟨i, x, hx, h0⟩ := hu.1
      rcases hx with hx | hx
      · exact absurd (h1 i x hx) h0.ne'
      · refine ⟨i, x.swap, ?_, h0⟩
        simp only [Data.swap]
        cases hrow : D.row i <;> rw [hrow] at hx <;> simp only [Row.swap, Gone] at hx ⊢ <;> first | exact hx | (rw [hx])
    have hL' : 0 < D.swap.lik K (age (1 - t)) a b := by rw [lik_swap]; exact hL
    obtain ⟨t', ht', a', hlt⟩ := beaten_with_one_clock (K := K) (legal_swap hD) (e := e) (r := r.swap) (by simp only [Data.swap, he, Row.swap]) g1 g2
      (t := 1 - t) ⟨by linarith [ht.2], by linarith [ht.1]⟩ hb hL'
    have e1 := lik_swap (K := K) D (1 - t') a' b
    rw [sub_sub_cancel] at e1
    rw [e1, lik_swap] at hlt
    exact absurd (hmax (1 - t') ⟨by linarith [ht'.2], by linarith [ht'.1]⟩ a' b hbB hb) (not_le.2 hlt)
  · intro h2
    have g2 : ∃ i x, Gone x (D.row i) ∧ 0 < x.2 := by
      obtain ⟨i, x, hx, h0⟩ := hu.2
      rcases hx with hx | hx
      · exact absurd (h2 i x hx) h0.ne'
      · exact ⟨i, x, hx, h0⟩
    obtain ⟨t', ht', a', hlt⟩ := beaten_with_one_clock (K := K) hD he h2 g2 ⟨ht.1, ht.2.le⟩ hb hL
    exact absurd (hmax t' ⟨ht'.1.le, ht'.2⟩ a' b hbB hb) (not_le.2 hlt)

/-! ## In the page's words -/

/-- There is a best answer of the model: some `k ≥ 0`, place and shape (above 0, and in `B`) with the highest likelihood. -/
def Best (K : Law) (D : Data ι) (B : Set ℝ) : Prop :=
  ∃ k, 0 ≤ k ∧ ∃ a, ∃ b ∈ B, 0 < b ∧ ∀ k', 0 ≤ k' → ∀ a', ∀ b' ∈ B, 0 < b' → D.lik K (clock k') a' b' ≤ D.lik K (clock k) a b

/-- 3. *Some `k` has a likelihood at least as high as the highest at `t = 1`*, where the age is the second clock alone. -/
def AsGoodAsSecond (K : Law) (D : Data ι) (B : Set ℝ) : Prop :=
  ∃ k, 0 ≤ k ∧ ∃ a, ∃ b ∈ B, 0 < b ∧ ∀ a', ∀ b' ∈ B, 0 < b' → D.lik K (fun r => r.2) a' b' ≤ D.lik K (clock k) a b

lemma share_mem {k : ℝ} (hk : 0 ≤ k) : k / (1 + k) ∈ Ico (0 : ℝ) 1 := ⟨by positivity, (div_lt_one (by linarith)).2 (by linarith)⟩

lemma age_one : age 1 = fun r : ℝ × ℝ => r.2 := by funext r; simp [age]

lemma best_iff : Best K D B ↔ BestBelow K D (fun _ => 1) B := by
  constructor
  · rintro ⟨k, hk, a, b, hbB, hb, h⟩
    refine ⟨_, share_mem hk, a + b * log (1 / (1 + k)), b, hbB, hb, fun t' ht' a' b' hbB' hb' => ?_⟩
    rw [one_mul, one_mul, ← lik_share D hk, lik_share' D ht'.2]
    exact h _ (div_nonneg ht'.1 (by linarith [ht'.2])) _ b' hbB' hb'
  · rintro ⟨t, ht, a, b, hbB, hb, h⟩
    refine ⟨t / (1 - t), div_nonneg ht.1 (by linarith [ht.2]), a - b * log (1 - t), b, hbB, hb, fun k' hk' a' b' hbB' hb' => ?_⟩
    have := h _ (share_mem hk') (a' + b' * log (1 / (1 + k'))) b' hbB' hb'
    rwa [one_mul, one_mul, ← lik_share D hk', lik_share' D ht.2] at this

lemma three_iff : AsGoodAsSecond K D B ↔ AsGoodBelow K D (fun _ => 1) B := by
  constructor
  · rintro ⟨k, hk, a, b, hbB, hb, h⟩
    refine ⟨_, share_mem hk, a + b * log (1 / (1 + k)), b, hbB, hb, fun a' b' hbB' hb' => ?_⟩
    rw [one_mul, one_mul, ← lik_share D hk, age_one]
    exact h a' b' hbB' hb'
  · rintro ⟨t, ht, a, b, hbB, hb, h⟩
    refine ⟨t / (1 - t), div_nonneg ht.1 (by linarith [ht.2]), a - b * log (1 - t), b, hbB, hb, fun a' b' hbB' hb' => ?_⟩
    have := h a' b' hbB' hb'
    rwa [one_mul, one_mul, lik_share' D ht.2, age_one] at this

/-- **Theorem 1** of equivalence_ageing.rst (Weibull, LogNormal, LogLogistic). Let there be an exact failure, any censoring, no late entry and no covariates. There is a best answer if and only if all three hold: no share of the clocks gives one combined age; not all exact failures, units
running and starts of intervals read 0 on one and the same clock; and some `k` has a likelihood at least as high as the highest with the second clock alone. -/
theorem two_clocks_best_iff (hD : D.Legal) (hf : ∃ e r, D.row e = .failedAt r) (hu : BothUsed D) :
    Best K D univ ↔ NoOneAge D ∧ NotOneClock D ∧ AsGoodAsSecond K D univ := by
  obtain ⟨e, r, he⟩ := hf
  rw [best_iff, three_iff]
  have c : ContinuousOn (fun _ : ℝ => (1 : ℝ)) (Icc 0 1) := continuousOn_const
  exact ⟨fun h => ⟨needs_one hD he c (fun _ _ => one_pos) h, needs_two hD he hu h, needs_three hD c h⟩,
    fun ⟨h1, h2, h3⟩ => best_enough hD (not_at_zero hD h2) he isClosed_univ ⟨1, mem_univ _, one_pos⟩ (.inr h1) c (fun _ _ => one_pos) h3⟩

/-- **Theorem 2** of equivalence_ageing.rst (Exponential): with the shape held at 1 the same holds without the first condition. -/
theorem two_clocks_best_iff_exponential (hD : D.Legal) (hf : ∃ e r, D.row e = .failedAt r) (hu : BothUsed D) :
    Best K D {1} ↔ NotOneClock D ∧ AsGoodAsSecond K D {1} := by
  obtain ⟨e, r, he⟩ := hf
  rw [best_iff, three_iff]
  have c : ContinuousOn (fun _ : ℝ => (1 : ℝ)) (Icc 0 1) := continuousOn_const
  exact ⟨fun h => ⟨needs_two hD he hu h, needs_three hD c h⟩,
    fun ⟨h2, h3⟩ => best_enough hD (not_at_zero hD h2) he isClosed_singleton ⟨1, rfl, one_pos⟩ (.inl (bddAbove_singleton)) c (fun _ _ => one_pos) h3⟩

/-- The **Corollary** to Theorem 1: the third condition holds of itself where some exact failure has not been on the second clock at all, as the likelihood with that clock alone is then 0. -/
theorem two_clocks_third_of_itself (hD : D.Legal) {e : ι} {r : ℝ × ℝ} (he : D.row e = .failedAt r) (hr : r.2 = 0) (hB : ∃ b ∈ B, 0 < b) : AsGoodAsSecond K D B := by
  obtain ⟨b, hbB, hb⟩ := hB
  refine ⟨1, zero_le_one, 0, b, hbB, hb, fun a' b' _ _ => ?_⟩
  have h0 : D.lik K (fun r => r.2) a' b' = 0 := Finset.prod_eq_zero (Finset.mem_univ e) (by
    rw [he]; simp only [Row.term, dens]; rw [ite_eq_right (by rw [hr]; exact lt_irrefl 0), zero_rpow (hD.weights e).ne'])
  rw [h0, show clock 1 = fun r => r.1 + 1 * r.2 from rfl, lik_share D zero_le_one]
  exact lik_nonneg hD ⟨(share_mem zero_le_one).1, (share_mem zero_le_one).2.le⟩ hb

/-- **Deciding 1**: two failures that differ have one combined age at `k = (h₁ - h₂) / (s₂ - s₁)` alone, and at none if the second clocks agree. -/
theorem two_failures_one_age {p q : ℝ × ℝ} (hne : p ≠ q) {k : ℝ} : clock k p = clock k q ↔ p.2 ≠ q.2 ∧ k = (p.1 - q.1) / (q.2 - p.2) := by
  unfold clock
  constructor
  · intro h
    have h2 : p.2 ≠ q.2 := fun h2 => hne (Prod.ext (by rw [h2] at h; linarith) h2)
    refine ⟨h2, ?_⟩
    rw [eq_div_iff (sub_ne_zero.2 (Ne.symm h2))]; linarith
  · rintro ⟨h2, rfl⟩
    have := sub_ne_zero.2 (Ne.symm h2)
    field_simp; ring

/-! ## A power rate of ageing, with the power held -/

section Power

/-- What the failures' rates of ageing add: a failure at the age `x`, with `U` gathered since its services, and at the time `s` since the last one, has the factor `(1 + κ s^p) / (x + κ U)`, `κ = θ^(-p)`. By the share, `κ = t / (1 - t)`. -/
noncomputable def rateFactor (D : Data ι) (v : ι → ℝ) (t : ℝ) : ℝ :=
  ∏ i, (match D.row i with | .failedAt r => ((1 - t) + t * v i) / age t r | _ => 1) ^ D.n i

/-- The likelihood of the power rate at `κ`: with `x` and `U` as the readings of two clocks, times the failures' rates over their ages. -/
noncomputable def powerLik (K : Law) (D : Data ι) (v : ι → ℝ) (kap a b : ℝ) : ℝ :=
  (∏ i, (match D.row i with | .failedAt r => (1 + kap * v i) / clock kap r | _ => 1) ^ D.n i) * D.lik K (clock kap) a b

variable {v : ι → ℝ}

/-- Every reading has both above 0: any use gathers some of both. (An interval from the age 0 is a unit found failed.) -/
def BothPos (D : Data ι) : Prop := ∀ i r, Reached r (D.row i) ∨ Gone r (D.row i) → 0 < r.1 ∧ 0 < r.2

lemma age_pos' {t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) {r : ℝ × ℝ} (h1 : 0 < r.1) (h2 : 0 < r.2) : 0 < age t r := by
  unfold age
  rcases ht.1.eq_or_lt with h | h
  · rw [← h]; linarith
  · have := mul_pos h h2; have := mul_nonneg (sub_nonneg.2 ht.2) h1.le; linarith

lemma factor_pos (hp : BothPos D) (hv : ∀ i, 0 < v i) {t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) : 0 < rateFactor D v t := by
  refine Finset.prod_pos fun i _ => rpow_pos_of_pos ?_ _
  cases hrow : D.row i with
  | failedAt r =>
    have := hp i r (.inl (by rw [hrow]; rfl))
    have h1 := age_pos' ht (r := (1, v i)) one_pos (hv i)
    simp only [age, mul_one] at h1
    exact div_pos h1 (age_pos' ht this.1 this.2)
  | _ => exact one_pos

lemma one_factor_cont {r : ℝ × ℝ} (h1 : 0 < r.1) (h2 : 0 < r.2) {c n : ℝ} (hc : 0 < c) : ContinuousOn (fun t => (((1 - t) + t * c) / age t r) ^ n) (Icc 0 1) := by
  have d1 : ContinuousOn (fun t : ℝ => (1 - t) + t * c) (Icc 0 1) := by fun_prop
  have d2 : ContinuousOn (fun t => ((1 - t) + t * c) / age t r) (Icc 0 1) := d1.div (cont_age_at r).continuousOn fun t ht => (age_pos' ht h1 h2).ne'
  refine d2.rpow_const fun t ht => .inl ?_
  have h3 := age_pos' ht (r := (1, c)) one_pos hc
  simp only [age, mul_one] at h3
  exact (div_pos h3 (age_pos' ht h1 h2)).ne'

lemma factor_cont (hp : BothPos D) (hv : ∀ i, 0 < v i) : ContinuousOn (rateFactor D v) (Icc 0 1) := by
  have each : ∀ i, ContinuousOn (fun t => (match D.row i with | .failedAt r => ((1 - t) + t * v i) / age t r | _ => 1) ^ D.n i) (Icc 0 1) := fun i => by
    cases hrow : D.row i with
    | failedAt r =>
      have h0 := hp i r (.inl (by rw [hrow]; rfl))
      exact one_factor_cont h0.1 h0.2 (hv i)
    | _ => exact continuousOn_const (c := (1 : ℝ) ^ D.n i)
  exact continuousOn_finsetProd _ fun i _ => each i

lemma factor_share {k : ℝ} (hk : 0 ≤ k) : (∏ i, (match D.row i with | .failedAt r => (1 + k * v i) / clock k r | _ => 1) ^ D.n i) = rateFactor D v (k / (1 + k)) := by
  have hd : 0 < 1 + k := by linarith
  refine Finset.prod_congr rfl fun i _ => ?_
  cases D.row i with
  | failedAt r =>
    simp only
    congr 1
    have e1 : (1 - k / (1 + k)) + k / (1 + k) * v i = (1 + k * v i) / (1 + k) := by field_simp; ring
    have e2 : age (k / (1 + k)) r = clock k r / (1 + k) := by unfold age clock; field_simp; ring
    rw [e1, e2, div_div_div_cancel_right₀ hd.ne']
  | _ => rfl

/-- There is a best answer with the power held: `κ = θ^(-p)` from 0 (`θ = ∞`, no effect) up. -/
def PowerBest (K : Law) (D : Data ι) (v : ι → ℝ) (B : Set ℝ) : Prop :=
  ∃ k, 0 ≤ k ∧ ∃ a, ∃ b ∈ B, 0 < b ∧ ∀ k', 0 ≤ k' → ∀ a', ∀ b' ∈ B, 0 < b' → powerLik K D v k' a' b' ≤ powerLik K D v k a b

/-- Some `θ > 0` does at least as well as the limit at `θ = 0`: there the ages are `U` alone and the factors `s^p / U`. -/
def PowerAsGood (K : Law) (D : Data ι) (v : ι → ℝ) (B : Set ℝ) : Prop :=
  ∃ k, 0 ≤ k ∧ ∃ a, ∃ b ∈ B, 0 < b ∧ ∀ a', ∀ b' ∈ B, 0 < b' →
    (∏ i, (match D.row i with | .failedAt r => v i / r.2 | _ => 1) ^ D.n i) * D.lik K (fun r => r.2) a' b' ≤ powerLik K D v k a b

lemma power_share {k : ℝ} (hk : 0 ≤ k) (a b : ℝ) : powerLik K D v k a b = rateFactor D v (k / (1 + k)) * D.lik K (age (k / (1 + k))) (a + b * log (1 / (1 + k))) b := by
  rw [powerLik, factor_share hk]; congr 1; exact lik_share D hk a b

lemma share_back {t : ℝ} (ht : t ∈ Ico (0 : ℝ) 1) : 0 ≤ t / (1 - t) ∧ t / (1 - t) / (1 + t / (1 - t)) = t := by
  have hd : 0 < 1 - t := by linarith [ht.2]
  refine ⟨div_nonneg ht.1 hd.le, ?_⟩
  field_simp; ring

lemma power_back {t : ℝ} (ht : t ∈ Ico (0 : ℝ) 1) (a b : ℝ) : rateFactor D v t * D.lik K (age t) a b = powerLik K D v (t / (1 - t)) (a - b * log (1 - t)) b := by
  obtain ⟨h0, h1⟩ := share_back ht
  have hd : 0 < 1 - t := by linarith [ht.2]
  rw [power_share h0, h1]
  congr 2
  have : 1 / (1 + t / (1 - t)) = 1 - t := by field_simp; ring
  rw [this]; ring

lemma power_best_iff : PowerBest K D v B ↔ BestBelow K D (rateFactor D v) B := by
  constructor
  · rintro ⟨k, hk, a, b, hbB, hb, h⟩
    refine ⟨_, share_mem hk, a + b * log (1 / (1 + k)), b, hbB, hb, fun t' ht' a' b' hbB' hb' => ?_⟩
    rw [← power_share hk, power_back ht']
    exact h _ (share_back ht').1 _ b' hbB' hb'
  · rintro ⟨t, ht, a, b, hbB, hb, h⟩
    refine ⟨t / (1 - t), (share_back ht).1, a - b * log (1 - t), b, hbB, hb, fun k' hk' a' b' hbB' hb' => ?_⟩
    rw [power_share hk', ← power_back ht]
    exact h _ (share_mem hk') _ b' hbB' hb'

lemma power_three_iff : PowerAsGood K D v B ↔ AsGoodBelow K D (rateFactor D v) B := by
  have e : (∏ i, (match D.row i with | .failedAt r => v i / r.2 | _ => 1) ^ D.n i) = rateFactor D v 1 := by
    refine Finset.prod_congr rfl fun i _ => ?_
    cases D.row i <;> simp [age]
  constructor
  · rintro ⟨k, hk, a, b, hbB, hb, h⟩
    refine ⟨_, share_mem hk, a + b * log (1 / (1 + k)), b, hbB, hb, fun a' b' hbB' hb' => ?_⟩
    rw [← power_share hk, age_one, ← e]
    exact h a' b' hbB' hb'
  · rintro ⟨t, ht, a, b, hbB, hb, h⟩
    refine ⟨t / (1 - t), (share_back ht).1, a - b * log (1 - t), b, hbB, hb, fun a' b' hbB' hb' => ?_⟩
    rw [← power_back ht, e, ← age_one]
    exact h a' b' hbB' hb'

lemma power_not_at_zero (hp : BothPos D) {e : ι} {r : ℝ × ℝ} (he : D.row e = .failedAt r) : NotAtZero D := by
  have := hp e r (.inl (by rw [he]; rfl))
  rintro t (rfl | rfl)
  · exact ⟨e, r, by rw [he]; rfl, age_pos' ⟨le_rfl, zero_le_one⟩ this.1 this.2⟩
  · exact ⟨e, r, by rw [he]; rfl, age_pos' ⟨zero_le_one, le_rfl⟩ this.1 this.2⟩

/-- **Theorem 9**, 1, of equivalence_ageing.rst (power rate with `p` held; an exact failure, any censoring, no late entry). `x` and `U = Σ g^(p+1) / (p+1)` of an item are its two readings, and `v i = s i ^ p` with `s i` the time since the last service. A Weibull, LogNormal or LogLogistic has a best
answer if and only if no `θ`, 0 and infinity among them, gives one effective age that suits every row, and some `θ > 0` does at least as well as the limit at 0. For an Exponential the first is not needed. -/
theorem power_rate_best_iff (hD : D.Legal) (hf : ∃ e r, D.row e = .failedAt r) (hp : BothPos D) (hv : ∀ i, 0 < v i) :
    (PowerBest K D v univ ↔ NoOneAge D ∧ PowerAsGood K D v univ) ∧ (PowerBest K D v {1} ↔ PowerAsGood K D v {1}) := by
  obtain ⟨e, r, he⟩ := hf
  have c := factor_cont hp hv
  have c0 := fun t (ht : t ∈ Icc (0 : ℝ) 1) => factor_pos hp hv ht
  have hz := power_not_at_zero hp he
  rw [power_best_iff, power_three_iff, power_best_iff, power_three_iff]
  exact ⟨⟨fun h => ⟨needs_one hD he c c0 h, needs_three hD c h⟩, fun ⟨h1, h3⟩ => best_enough hD hz he isClosed_univ ⟨1, mem_univ _, one_pos⟩ (.inr h1) c c0 h3⟩,
    ⟨fun h => needs_three hD c h, fun h3 => best_enough hD hz he isClosed_singleton ⟨1, rfl, one_pos⟩ (.inl bddAbove_singleton) c c0 h3⟩⟩

end Power

end Surpyval.EquivalenceBest

#print axioms Surpyval.EquivalenceBest.two_clocks_best_iff
#print axioms Surpyval.EquivalenceBest.two_clocks_best_iff_exponential
#print axioms Surpyval.EquivalenceBest.two_clocks_third_of_itself
#print axioms Surpyval.EquivalenceBest.two_failures_one_age
#print axioms Surpyval.EquivalenceBest.power_rate_best_iff
