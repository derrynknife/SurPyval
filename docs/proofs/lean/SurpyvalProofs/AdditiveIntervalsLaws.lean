import SurpyvalProofs.AdditiveIntervals

/-!
# Additive hazards with units found failed, intervals and windows: the six laws

Theorem A11 of `docs/proofs/additive_distributional.rst` for the laws with a place and a spread (`additive_no_limit_laws`). Each gathers evenly at every age `A > 0`.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveIntervalsLaws

open Surpyval.AdditiveDefinitions Surpyval.AdditiveNoLimit Surpyval.AdditiveIntervals

/-- A law of the age itself, whose life can start below 0. -/
def OnTheLine : Law → Prop
  | .gumbel | .logistic | .normal => True
  | _ => False

/-- `x h₀ / H₀` is above one number that is above 1, at all ages of a range at once. -/
lemma law_even (L : Law) {A r b : ℝ} (hA : 0 < A) (hr : A < r) (hrb : r ≤ b) (hok : L.Reaches A b) :
    ∃ κ > 1, ∀ᶠ s in atTop, ∀ x ∈ Icc r b, κ * (L.base (L.y A) s).cum x ≤ x * (L.base (L.y A) s).haz x := by
  have hb0 : 0 < b := hA.trans (hr.trans_le hrb)
  have hδr : 0 < L.y r - L.y A := sub_pos.2 (L.y_lt hA hr)
  have hδb : 0 < L.y b - L.y A := sub_pos.2 (L.y_lt hA (hr.trans_le hrb))
  have hymono : ∀ {a c}, 0 < a → a ≤ c → L.y a ≤ L.y c := fun ha hac => by
    rcases hac.eq_or_lt with rfl | h
    exacts [le_rfl, (L.y_lt ha h).le]
  -- the share is the least at the last age
  have hshare : ∀ x ∈ Icc r b, b * L.J b / (L.y b - L.y A) ≤ x * L.J x / (L.y x - L.y A) := by
    intro x hx
    have hx0 : 0 < x := hA.trans (hr.trans_le hx.1)
    have hxA : 0 < L.y x - L.y A := hδr.trans_le (sub_le_sub_right (hymono (hA.trans hr) hx.1) _)
    have hlog : ∀ c : ℝ, 0 < c → c * (1 / c) = 1 := fun c hc => by field_simp
    have k1 : ∀ δx δb : ℝ, 0 < δx → δx ≤ δb → 1 / δb ≤ 1 / δx := fun δx δb h1 h2 => one_div_le_one_div_of_le h1 h2
    have k2 : 0 < x - A → b * 1 / (b - A) ≤ x * 1 / (x - A) := fun h => by
      rw [div_le_div_iff₀ (by linarith [hx.2]) h]; nlinarith [hx.2]
    have k3 := k1 _ _ hxA (sub_le_sub_right (hymono hx0 hx.2) _)
    cases L
    · simp only [Law.J, hlog x hx0, hlog b hb0]; exact k3
    · exact k2 hxA
    · simp only [Law.J, hlog x hx0, hlog b hb0]; exact k3
    · exact k2 hxA
    · simp only [Law.J, hlog x hx0, hlog b hb0]; exact k3
    · exact k2 hxA
  set m := b * L.J b / (L.y b - L.y A) with hm
  have hm0 : 0 < m := div_pos (mul_pos hb0 (L.J_pos hb0)) hδb
  -- a share of `G` below `z g`
  obtain ⟨q, hq, hz⟩ : ∃ q, 1 < q * m ∧ ∀ᶠ z in atTop, q * L.G z ≤ z * L.g z := by
    have h2m : 1 < 2 / m * m := by rw [div_mul_cancel₀ _ hm0.ne']; norm_num
    have hlogb : b * (1 / b) = 1 := by field_simp
    have hyage : 1 < b * 1 / (b - A) → ∃ q, 0 ≤ q ∧ q < 1 ∧ 1 < q * (b * 1 / (b - A)) := fun h => by
      obtain ⟨q, h1, h2⟩ := exists_between ((div_lt_one (by linarith)).2 h)
      have hp : 0 < b * 1 / (b - A) := by linarith
      rw [div_lt_iff₀ hp] at h1
      exact ⟨q, by by_contra hn; nlinarith [not_le.1 hn], h2, h1⟩
    have hb1 : 0 < b - A → 1 < b * 1 / (b - A) := fun h => by rw [lt_div_iff₀ h]; linarith
    cases L with
    | weibull => exact ⟨2 / m, h2m, Law.late_exp _⟩
    | gumbel => exact ⟨2 / m, h2m, Law.late_exp _⟩
    | logistic =>
      obtain ⟨q, h0, h1, h2⟩ := hyage (hb1 hδb)
      exact ⟨q, h2, Law.late_logistic h0 h1⟩
    | normal =>
      obtain ⟨q, h0, h1, h2⟩ := hyage (hb1 hδb)
      exact ⟨q, h2, Law.late_normal h0 (by linarith)⟩
    | logLogistic =>
      have h1 : m = 1 / (log b - log A) := by rw [hm]; simp only [Law.J, Law.y, hlogb]
      have h2 : log b - log A < 1 := by
        have := log_lt_log hb0 hok
        rw [log_mul (exp_ne_zero _) hA.ne', log_exp] at this; linarith
      have h3 : 0 < log b - log A := hδb
      refine ⟨(1 + (log b - log A)) / 2, ?_, Law.late_logistic (by linarith) (by linarith)⟩
      rw [h1, mul_one_div, lt_div_iff₀ h3]; linarith
    | logNormal =>
      have h1 : m = 1 / (log b - log A) := by rw [hm]; simp only [Law.J, Law.y, hlogb]
      have h2 : log b - log A < 2 := by
        have := log_lt_log hb0 hok
        rw [log_mul (exp_ne_zero _) hA.ne', log_exp] at this; linarith
      have h3 : 0 < log b - log A := hδb
      refine ⟨(2 + (log b - log A)) / 2, ?_, Law.late_normal (by linarith) (by linarith)⟩
      rw [h1, mul_one_div, lt_div_iff₀ h3]; linarith
  refine ⟨q * m, hq, ?_⟩
  obtain ⟨Z, hZ⟩ := eventually_atTop.1 hz
  have ht : Tendsto (fun s : ℝ => s * (L.y r - L.y A)) atTop atTop := tendsto_id.atTop_mul_const hδr
  filter_upwards [ht.eventually_ge_atTop Z, eventually_gt_atTop 0] with s hs hs0 x hx
  have hx0 : 0 < x := hA.trans (hr.trans_le hx.1)
  have hδ : L.y r - L.y A ≤ L.y x - L.y A := sub_le_sub_right (hymono (hA.trans hr) hx.1) _
  have hδ0 : 0 < L.y x - L.y A := hδr.trans_le hδ
  have h1 := hZ (s * (L.y x - L.y A)) (hs.trans (mul_le_mul_of_nonneg_left hδ hs0.le))
  have hG := L.G_pos (s * (L.y x - L.y A))
  have hq0 : 0 < q := by by_contra hn; nlinarith [mul_nonpos_of_nonpos_of_nonneg (not_lt.1 hn) hm0.le]
  simp only [Law.base]
  calc q * m * L.G (s * (L.y x - L.y A)) = m * (q * L.G (s * (L.y x - L.y A))) := by ring
    _ ≤ x * L.J x / (L.y x - L.y A) * (q * L.G (s * (L.y x - L.y A))) := mul_le_mul_of_nonneg_right (hshare x hx) (by positivity)
    _ ≤ x * L.J x / (L.y x - L.y A) * (s * (L.y x - L.y A) * L.g (s * (L.y x - L.y A))) :=
        mul_le_mul_of_nonneg_left h1 (div_nonneg (mul_pos hx0 (L.J_pos hx0)).le hδ0.le)
    _ = _ := by field_simp

/-- The six laws gather evenly at every age, with the place there and the spread going to 0. -/
lemma law_gathers_evenly (L : Law) {A : ℝ} (hA : 0 < A) : GathersEvenly atTop (fun s => L.base (L.y A) s) A (L.Reaches A) where
  haz_nonneg := (law_gathers L hA).haz_nonneg
  cum_nonneg := Eventually.of_forall fun s x _ => (L.base_cum_pos _ _ _).le
  slope := Eventually.of_forall fun s x hx => L.base_haz _ _ hx
  before x hx h := (L.before hx h).1
  cum_at := (law_gathers L hA).cum_at
  haz_at := (L.at_place hA).2
  later x hx := by
    have hx0 : 0 < x := hA.trans hx
    have hδ : 0 < L.y x - L.y A := sub_pos.2 (L.y_lt hA hx)
    have ht : Tendsto (fun s : ℝ => s * (L.y x - L.y A)) atTop atTop := tendsto_id.atTop_mul_const hδ
    refine ⟨L.G_atTop.comp ht, ?_⟩
    refine tendsto_atTop_mono' _ ?_ (tendsto_id.atTop_mul_const (mul_pos (L.g_pos 0) (L.J_pos hx0)))
    filter_upwards [eventually_ge_atTop 0] with s hs
    simp only [Law.base, id]
    have := L.g_mono.monotone (show 0 ≤ s * (L.y x - L.y A) by positivity)
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right this (L.J_pos hx0).le) hs
  even r b h1 h2 h3 := law_even L hA h1 h2 h3

variable {ι : Type*} [Fintype ι] {p : ℕ} {D : ι → LookedRow p} {A : ℝ} {R : Finset ℝ} {u : ℝ → Fin p → ℝ} {d : Fin p → ℝ}

/-- **Theorem A11** of additive_distributional.rst, for the six laws with a place and a spread. Let `A` be the last failure at a known age. Under the conditions 1 (`Cancels`, with every cancelled age and every dead age at which something is taken below `e A` for a LogLogistic and `e ^ 2 A` for
a LogNormal) and 2 (`Helps`) the log-likelihood has no upper limit. A unit seen at 0 is possible only with a law of the age itself. -/
theorem additive_no_limit_laws (L : Law) (hD : ∀ i, (D i).Legal) (hA : 0 < A) (hc : Cancels D A R u (L.Reaches A)) (hh : Helps D A R u d)
    (hzero : (∃ i, (D i).SeenAtZero ∨ (D i).l' = (0 : ℝ)) → OnTheLine L) (hlast : ∀ i x, (D i).look = .failed x → x ≤ A) (hat : ∃ i, (D i).look = .failed A) :
    ∀ M : ℝ, ∃ m s β, 0 < s ∧ LookedFinite D (L.base m s) β ∧ M < lookedLik D (L.base m s) β := by
  have hz : (∃ i, (D i).SeenAtZero ∨ (D i).l' = (0 : ℝ)) → ZeroGone atTop (fun s => L.base (L.y A) s) := fun h => by
    have hL := hzero h
    have ht : Tendsto (fun s : ℝ => s * (0 - A)) atTop atBot := tendsto_id.atTop_mul_const_of_neg (by linarith)
    have hcum : (∀ x, L.y x = x) → (∀ x, L.J x = 1) → ZeroGone atTop (fun s => L.base (L.y A) s) := fun hy hJ => by
      constructor
      · simp only [Law.base, hy]; exact L.G_atBot.comp ht
      · filter_upwards [eventually_ge_atTop 0] with s hs
        simp only [Law.base, hJ, mul_one]; exact mul_nonneg hs (L.g_pos _).le
    cases L with
    | weibull => exact absurd hL id
    | logLogistic => exact absurd hL id
    | logNormal => exact absurd hL id
    | gumbel => exact hcum (fun _ => rfl) fun _ => rfl
    | logistic => exact hcum (fun _ => rfl) fun _ => rfl
    | normal => exact hcum (fun _ => rfl) fun _ => rfl
  obtain ⟨β, h1, h2⟩ := additive_no_limit_looked (law_gathers_evenly L hA) hD hc hh hA hz hlast hat
  intro M
  obtain ⟨s, k1, k2, k3⟩ := (h1.and ((h2.eventually_gt_atTop M).and (eventually_gt_atTop 0))).exists
  exact ⟨_, s, β s, k3, k1, k2⟩

end Surpyval.AdditiveIntervalsLaws

#print axioms Surpyval.AdditiveIntervalsLaws.additive_no_limit_laws
