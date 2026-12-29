import SurpyvalProofs.EquivalenceGaps
import SurpyvalProofs.EquivalenceRange
import SurpyvalProofs.EquivalenceGammaShape

/-!
# The ends of a cover

`docs/proofs/equivalence_ageing.rst`, "The cover", "An edge that the model does not have", the Gamma in Theorem 12, and what follows Theorem 14: how the code settles all of a half-line at once, and how it knows that there is no best answer.
-/

open Real Set Filter Topology

namespace Surpyval.EquivalenceHalfLines

open Surpyval.EquivalenceGaps Surpyval.EquivalenceGammaShape

/-! ## The Gamma's ceiling over a range -/

/-- **Theorem 12** of equivalence_ageing.rst for a Gamma: `N G(S / N)` bends up and falls in `S`, as `equivalence_range_of_convex` asks. -/
theorem gamma_ceiling_bends_up {N : ℝ} (hN : 0 < N) : ConvexOn ℝ (Ioi 0) (fun s => N * topOf (s / N)) ∧ AntitoneOn (fun s => N * topOf (s / N)) (Ioi 0) := by
  refine ⟨⟨convex_Ioi 0, fun x (hx : 0 < x) y (hy : 0 < y) a b ha hb hab => ?_⟩, fun x (hx : 0 < x) y (hy : 0 < y) hxy => ?_⟩
  · have hz : 0 < a * x + b * y := by
      rcases ha.eq_or_lt with h | h
      · rw [← h] at hab ⊢; rw [zero_add] at hab; rw [hab]; linarith
      · have := mul_pos h hx; have := mul_nonneg hb hy.le; linarith
    simp only [smul_eq_mul]
    obtain ⟨al, hal, h⟩ := topOf_eq (div_pos hz hN)
    have h1 := mul_le_mul_of_nonneg_left (le_topOf (div_pos hx hN) hal) (mul_nonneg ha hN.le)
    have h2 := mul_le_mul_of_nonneg_left (le_topOf (div_pos hy hN) hal) (mul_nonneg hb hN.le)
    rw [h]
    have e : N * (rise al - al * ((a * x + b * y) / N)) = a * N * (rise al - al * (x / N)) + b * N * (rise al - al * (y / N)) := by
      have : b = 1 - a := by linarith
      subst this; field_simp; ring
    rw [e]; linarith
  · exact mul_le_mul_of_nonneg_left (topOf_anti.antitoneOn (mem_Ioi.2 (div_pos hx hN)) (mem_Ioi.2 (div_pos hy hN)) (div_le_div_of_nonneg_right hxy hN.le)) hN.le

/-! ## An edge that the model does not have -/

/-- "There is none", equivalence_ageing.rst. Let the value `V` be reached at the edge `t = 1` by some of the life's parameters `x₁`, and the likelihood there be the limit of that at `t < 1`. From `t₁` up to the edge let the ceiling of Theorems 11 and 12 be a convex function `U` that is `V` at the edge and below
`V` at `t₁`; and up to `t₁` let a cover show everything to be below `V`. Then the model, which has only `t < 1`, has no best answer. -/
theorem equivalence_none_at_edge {X : Type*} {L : X → ℝ → ℝ} {U : ℝ → ℝ} {V t1 : ℝ} (h1 : t1 < 1) (hU : ConvexOn ℝ (Icc t1 1) U) (he : U 1 = V) (hl : U t1 < V)
    (above : ∀ t ∈ Ico t1 1, ∀ x, L x t ≤ U t) (cover : ∀ t ∈ Ico (0 : ℝ) t1, ∀ x, L x t < V) {x1 : X} (hx : Tendsto (L x1) (𝓝[<] 1) (𝓝 V)) :
    ¬∃ x, ∃ t ∈ Ico (0 : ℝ) 1, ∀ x', ∀ t' ∈ Ico (0 : ℝ) 1, L x' t' ≤ L x t := by
  have below : ∀ t ∈ Ico (0 : ℝ) 1, ∀ x, L x t < V := fun t ht x => by
    rcases lt_or_ge t t1 with h | h
    · exact cover t ⟨ht.1, h⟩ x
    · refine (above t ⟨h, ht.2⟩ x).trans_lt ?_
      -- `t` is a mix of `t₁`, with a share above 0, and of 1
      have d : 0 < 1 - t1 := by linarith
      have h2 := hU.2 (left_mem_Icc.2 h1.le) (right_mem_Icc.2 h1.le) (div_nonneg (by linarith [ht.2]) d.le : 0 ≤ (1 - t) / (1 - t1)) (div_nonneg (by linarith) d.le : 0 ≤ (t - t1) / (1 - t1)) (by field_simp; ring)
      have e : ((1 - t) / (1 - t1)) • t1 + ((t - t1) / (1 - t1)) • (1 : ℝ) = t := by simp only [smul_eq_mul]; field_simp; ring
      rw [e, he] at h2
      simp only [smul_eq_mul] at h2
      have h3 := mul_lt_mul_of_pos_left hl (div_pos (by linarith [ht.2]) d : 0 < (1 - t) / (1 - t1))
      have h4 : (1 - t) / (1 - t1) * V + (t - t1) / (1 - t1) * V = V := by field_simp; ring
      linarith
  rintro ⟨x, t, ht, hm⟩
  have h2 : V ≤ L x t := le_of_tendsto hx (by filter_upwards [Ioo_mem_nhdsLT (zero_lt_one' ℝ)] with s hs using hm x1 s ⟨hs.1.le, hs.2⟩)
  exact absurd (below t ht x) (not_lt.2 h2)

/-- The same where no failure has a known age: at a shape `β` the ceiling is `V - β S(t)`, and `S` is at least a straight line that is 0 at the edge. If that line is above 0 at `t₁`, every shape is below `V` from `t₁` up to the edge. -/
theorem equivalence_edge_unseen {V t1 c t b s : ℝ} (h : 0 < c * (1 - t1)) (ht : t ∈ Ico t1 1) (hb : 0 < b) (hS : c * (1 - t) ≤ s) : V - b * s < V := by
  have hc : 0 < c := (pos_iff_pos_of_mul_pos h).2 (by linarith [ht.1, ht.2])
  have := mul_pos hc (by linarith [ht.2] : 0 < 1 - t)
  have := mul_pos hb (this.trans_le hS); linarith

/-! ## A clock with readings of 0 -/

section Clock

variable {ι : Type*} [Fintype ι]

/-- The slope of the log age `log (h + e^l s)` in `l = log k`. It is 0 if `s = 0`, 1 if `h = 0`, and rises to 1 in between. -/
noncomputable def clockSlope (r : ℝ × ℝ) (l : ℝ) : ℝ := exp l * r.2 / (r.1 + exp l * r.2)

lemma clock_moves {r : ℝ × ℝ} (h1 : 0 ≤ r.1) (h2 : 0 ≤ r.2) (h3 : 0 < r.1 + r.2) {l0 l : ℝ} (hl : l0 ≤ l) :
    clockSlope r l0 * (l - l0) ≤ log (r.1 + exp l * r.2) - log (r.1 + exp l0 * r.2) ∧ log (r.1 + exp l * r.2) - log (r.1 + exp l0 * r.2) ≤ (if r.2 = 0 then 0 else 1) * (l - l0) := by
  have pos : ∀ l, 0 < r.1 + exp l * r.2 := fun l => by
    rcases h2.eq_or_lt with h | h
    · rw [← h] at h3 ⊢; linarith
    · have := mul_pos (exp_pos l) h; linarith
  rw [← log_div (pos l).ne' (pos l0).ne']
  set p := clockSlope r l0 with hp
  have p0 : 0 ≤ p := div_nonneg (mul_nonneg (exp_pos _).le h2) (pos l0).le
  have p1 : p ≤ 1 := (div_le_one (pos l0)).2 (by linarith)
  have e : (r.1 + exp l * r.2) / (r.1 + exp l0 * r.2) = (1 - p) + p * exp (l - l0) := by
    have a1 := (pos l0).ne'
    have a2 := (exp_pos l0).ne'
    rw [hp, clockSlope, exp_sub, div_eq_iff a1]
    have a3 : exp l0 * r.2 / (r.1 + exp l0 * r.2) * (r.1 + exp l0 * r.2) = exp l0 * r.2 := div_mul_cancel₀ _ a1
    have a4 : exp l / exp l0 * exp l0 = exp l := div_mul_cancel₀ _ a2
    linear_combination (1 - exp l / exp l0) * a3 - r.2 * a4
  have ep : 0 < (1 - p) + p * exp (l - l0) := by rw [← e]; exact div_pos (pos l) (pos l0)
  rw [e]
  constructor
  · have := convexOn_exp.2 (mem_univ (0 : ℝ)) (mem_univ (l - l0)) (sub_nonneg.2 p1) p0 (by ring)
    simp only [smul_eq_mul, mul_zero, zero_add, exp_zero, mul_one] at this
    rwa [le_log_iff_exp_le ep]
  · split_ifs with h
    · have : p = 0 := by rw [hp, clockSlope, h, mul_zero, zero_div]
      rw [this]; simp
    · rw [one_mul, log_le_iff_le_exp ep]
      have : 1 ≤ exp (l - l0) := one_le_exp (by linarith)
      nlinarith

/-- "A clock with readings of 0", equivalence_ageing.rst. From `l₀ = log k₀` on `S = Σ w log(h + k s)` is at least a straight line in `log k`. If that line does not fall, `S` is at least what it is at `k₀`, on the whole half-line. (With the clocks exchanged it is the half-line to `k = 0`.) -/
theorem two_clocks_half_line {w : ι → ℝ} {r : ι → ℝ × ℝ} (h1 : ∀ i, 0 ≤ (r i).1) (h2 : ∀ i, 0 ≤ (r i).2) (h3 : ∀ i, 0 < (r i).1 + (r i).2) {l0 l : ℝ} (hl : l0 ≤ l) :
    let S := fun l => ∑ i, w i * log ((r i).1 + exp l * (r i).2)
    let c := ∑ i, w i * (if 0 ≤ w i then clockSlope (r i) l0 else if (r i).2 = 0 then 0 else 1)
    S l0 + c * (l - l0) ≤ S l ∧ (0 ≤ c → S l0 ≤ S l) := by
  intro S c
  have h : S l0 + c * (l - l0) ≤ S l := by
    simp only [S, c]
    rw [Finset.sum_mul, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    obtain ⟨a1, a2⟩ := clock_moves (h1 i) (h2 i) (h3 i) hl
    split_ifs with hw h0
    · have := mul_le_mul_of_nonneg_left a1 hw; linarith
    · rw [ite_eq_left h0] at a2
      have := mul_le_mul_of_nonpos_left a2 (not_le.1 hw).le; linarith
    · rw [ite_eq_right h0] at a2
      have := mul_le_mul_of_nonpos_left a2 (not_le.1 hw).le; linarith
  exact ⟨h, fun hc => by have := mul_nonneg hc (sub_nonneg.2 hl); linarith⟩

end Clock

/-! ## Ageing since a service, `b → ∞` -/

/-- "`b → ∞`", equivalence_ageing.rst: with `m` the longest gap, `M` times in the list, the log of the effective age is `b m - log b + e` with `e` between these two numbers for all `b ≥ b₀`. -/
theorem service_age_far {g : List ℝ} (hg : ∀ x ∈ g, 0 < x) {m : ℝ} (hm : m ∈ g) (hmax : ∀ x ∈ g, x ≤ m) {b0 b : ℝ} (h0 : 0 < b0) (hb : b0 ≤ b) :
    open Classical in log (g.count m * (1 - exp (-(b0 * m)))) ≤ log (effAge g b) - (b * m - log b) ∧ log (effAge g b) - (b * m - log b) ≤ log (g.map fun x => exp (-(b0 * (m - x)))).sum := by
  classical
  have hb0 : 0 < b := h0.trans_le hb
  have m0 := hg m hm
  have pv := effAge_pos (List.ne_nil_of_mem hm) hg b
  have q : 0 < 1 - exp (-(b0 * m)) := by
    have h1 := mul_pos h0 m0
    have : exp (-(b0 * m)) < 1 := exp_lt_one_iff.2 (by linarith)
    linarith
  set I := (g.map fun x => exp (-(b * (m - x))) - exp (-(b * m))).sum with hI
  have e : effAge g b = exp (b * m) / b * I := by
    rw [effAge_eq g hb0.ne', hI, ← List.sum_map_mul_left]; congr 1
    refine List.map_congr_left fun x _ => ?_
    have h1 : exp (-(b * (m - x))) = exp (b * x) * exp (-(b * m)) := by rw [← exp_add]; congr 1; ring
    have h2 : exp (b * m) * exp (-(b * m)) = 1 := by rw [← exp_add]; simp
    rw [h1]; linear_combination (-(exp (b * x)) / b + 1 / b) * h2
  have pI : 0 < I := by rw [e] at pv; exact (pos_iff_pos_of_mul_pos pv).1 (by positivity)
  have el : log (effAge g b) - (b * m - log b) = log I := by rw [e, log_mul (by positivity) pI.ne', log_div (exp_pos _).ne' hb0.ne', log_exp]; ring
  rw [el]
  have cM : (0 : ℝ) < g.count m := by exact_mod_cast List.count_pos_iff.2 hm
  constructor
  · refine log_le_log (mul_pos cM q) ?_
    rw [hI]
    clear hI pI el e pv cM hm
    induction g with
    | nil => simp
    | cons x g ih =>
      have h1 := ih (fun y hy => hg y (List.mem_cons_of_mem _ hy)) fun y hy => hmax y (List.mem_cons_of_mem _ hy)
      have hx := hg x (List.mem_cons_self ..)
      rw [List.map_cons, List.sum_cons, List.count_cons]
      have h2 : (if x = m then 1 else 0) * (1 - exp (-(b0 * m))) ≤ exp (-(b * (m - x))) - exp (-(b * m)) := by
        split_ifs with h
        · subst h; rw [sub_self, mul_zero, neg_zero, exp_zero, one_mul]
          exact sub_le_sub_left (exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_right hb hx.le))) _
        · rw [zero_mul, sub_nonneg, exp_le_exp]; have := mul_pos hb0 hx; linarith
      by_cases h : x = m
      · simp only [h, beq_self_eq_true, ite_true] at h2 ⊢; push_cast; linarith
      · have h' : (x == m) = false := by simpa using h
        simp only [h, h', ite_false, Bool.false_eq_true] at h2 ⊢; push_cast; linarith
  · refine log_le_log pI (List.sum_le_sum fun x hx => ?_)
    have h1 : exp (-(b * (m - x))) ≤ exp (-(b0 * (m - x))) := exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_right hb (sub_nonneg.2 (hmax x hx))))
    linarith [exp_pos (-(b * m))]

/-- What is left of the ceiling is a constant and `-N log(A + b T) + N log b - b E`. If its slope is not above 0 at `b₀` it falls from there on (`E`, the longest gaps less the last ones by weight, is never below 0); for `E = 0` and `T > 0` it goes one way, to `-N log T`. -/
theorem service_half_line_right {N A T E b0 b : ℝ} (hN : 0 ≤ N) (hT : 0 ≤ T) (hE0 : 0 ≤ E) (h0 : 0 < b0) (hS : 0 < A + b0 * T) (hb : b0 ≤ b) :
    let U := fun b => -N * log (A + b * T) + N * log b - b * E
    0 < A + b * T ∧ (N * A / (b0 * (A + b0 * T)) ≤ E → U b ≤ U b0) ∧ (E = 0 → 0 < T → U b ≤ max (U b0) (-N * log T)) := by
  intro U
  have pos : ∀ {b}, b0 ≤ b → 0 < A + b * T := fun {b} hb => by have := mul_le_mul_of_nonneg_right hb hT; linarith
  have hb1 : 0 < b := h0.trans_le hb
  refine ⟨pos hb, fun hE => ?_, fun hE hT0 => ?_⟩
  · have anti : AntitoneOn U (Ici b0) := by
      have d : ∀ x ∈ Ici b0, HasDerivAt U (N * A / (x * (A + x * T)) - E) x := fun x hx => by
        have hx0 : 0 < x := h0.trans_le hx
        have hp := pos hx
        have h1 : HasDerivAt (fun x : ℝ => A + x * T) T x := by simpa using ((hasDerivAt_id x).mul_const T).const_add A
        refine ((((h1.log hp.ne').const_mul (-N)).add ((hasDerivAt_log hx0.ne').const_mul N)).sub ((hasDerivAt_id x).mul_const E)).congr_deriv ?_
        have hp' := hp.ne'
        rw [one_mul, sub_left_inj, eq_div_iff (mul_pos hx0 hp).ne']
        have a1 : T / (A + x * T) * (A + x * T) = T := div_mul_cancel₀ _ hp'
        have a2 : x⁻¹ * x = 1 := inv_mul_cancel₀ hx0.ne'
        linear_combination (-N * x) * a1 + N * (A + x * T) * a2
      refine antitoneOn_of_deriv_nonpos (convex_Ici b0) (fun x hx => (d x hx).continuousAt.continuousWithinAt) (fun x hx => (d x (interior_subset hx)).differentiableAt.differentiableWithinAt) fun x hx => ?_
      have hx' := interior_subset hx
      rw [(d x hx').deriv, sub_nonpos]
      have hx0 : 0 < x := h0.trans_le hx'
      have hp := pos hx'
      rcases le_total 0 A with hA | hA
      · refine le_trans ?_ hE
        have h2 : b0 * (A + b0 * T) ≤ x * (A + x * T) := mul_le_mul hx' (by have := mul_le_mul_of_nonneg_right (mem_Ici.1 hx') hT; linarith) hS.le hx0.le
        exact div_le_div_of_nonneg_left (mul_nonneg hN hA) (mul_pos h0 hS) h2
      · exact (div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos hN hA) (mul_pos hx0 hp).le).trans hE0
    exact anti self_mem_Ici hb hb
  · have e : ∀ {b}, b0 ≤ b → U b = -N * log (A / b + T) := fun {b} hb => by
      have hb1 : 0 < b := h0.trans_le hb
      have : A / b + T = (A + b * T) / b := by field_simp
      rw [this, log_div (pos hb).ne' hb1.ne']; simp only [U, hE]; ring
    rw [e hb, e le_rfl]
    have q : ∀ {b}, b0 ≤ b → 0 < A / b + T := fun {b} hb => by
      have hb1 : 0 < b := h0.trans_le hb
      have : A / b + T = (A + b * T) / b := by field_simp
      rw [this]; exact div_pos (pos hb) hb1
    rcases le_total 0 A with hA | hA
    · refine le_max_of_le_right (mul_le_mul_of_nonpos_left (log_le_log hT0 ?_) (by linarith))
      have := div_nonneg hA hb1.le; linarith
    · refine le_max_of_le_left (mul_le_mul_of_nonpos_left (log_le_log (q le_rfl) ?_) (by linarith))
      have : A / b0 ≤ A / b := by rw [div_le_div_iff₀ h0 hb1]; exact mul_le_mul_of_nonpos_left hb hA
      linarith

/-- The same end for an Exponential: its ceiling is a constant and `N log b - b T - b E`, which falls from where `T + E ≥ N / b`. -/
theorem service_half_line_right_exponential {N T E b0 b : ℝ} (hN : 0 ≤ N) (h0 : 0 < b0) (hb : b0 ≤ b) (h : N / b0 ≤ T + E) : N * log b - b * T - b * E ≤ N * log b0 - b0 * T - b0 * E := by
  have hb1 : 0 < b := h0.trans_le hb
  have h1 := log_le_sub_one_of_pos (div_pos hb1 h0)
  rw [log_div hb1.ne' h0.ne'] at h1
  have h2 := mul_le_mul_of_nonneg_left h1 hN
  have h3 := mul_le_mul_of_nonneg_right h (sub_nonneg.2 hb)
  have e : N * (b / b0 - 1) = N / b0 * (b - b0) := by field_simp
  linarith

/-- `α log α - α ≤ log Γ(α + 1)`. -/
lemma log_factorial {al : ℝ} (ha : 0 < al) : al * log al - al ≤ log (Gamma (al + 1)) := by
  set f : ℝ → ℝ := fun k => log (Gamma (k + 1)) - k * log k + k with hf
  have d : ∀ k, 0 < k → HasDerivAt f (GammaDirectDigamma.psi (k + 1) - log k) k := fun k hk => by
    have h1 : HasDerivAt (fun k => log (Gamma (k + 1))) (GammaDirectDigamma.psi (k + 1)) k := (GammaDirectDigamma.hasDerivAt_logGamma (k := k + 1) (by linarith)).comp_add_const k 1
    refine ((h1.sub ((hasDerivAt_id k).mul (hasDerivAt_log hk.ne'))).add (hasDerivAt_id k)).congr_deriv ?_
    simp only [id]; field_simp; ring
  have mono : MonotoneOn f (Ioi 0) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ioi 0) (fun k hk => (d k hk).continuousAt.continuousWithinAt) (fun k hk => (d k (interior_subset hk)).differentiableAt.differentiableWithinAt) fun k hk => ?_
    have hk' : 0 < k := interior_subset hk
    rw [(d k hk').deriv, GammaDirectDigamma.psi_add_one hk']
    linarith [GammaDirectDigamma.log_le_psi_add hk']
  have lim : Tendsto f (𝓝[>] 0) (𝓝 0) := by
    have h1 : Tendsto (fun k => log (Gamma (k + 1))) (𝓝 0) (𝓝 0) := by
      have := (GammaDirectDigamma.hasDerivAt_logGamma (k := 0 + 1) (by norm_num)).continuousAt.comp (f := fun k : ℝ => k + 1) (by fun_prop : ContinuousAt (fun k : ℝ => k + 1) 0)
      have h2 := this.tendsto
      simpa [Function.comp_def] using h2
    have h2 := (h1.sub (continuous_mul_log.tendsto 0)).add (continuous_id.tendsto (0 : ℝ))
    simp only [zero_mul, sub_zero, id, add_zero] at h2
    exact h2.mono_left nhdsWithin_le_nhds
  have := le_of_tendsto lim (by filter_upwards [Ioo_mem_nhdsGT ha] with k hk using mono (mem_Ioi.2 hk.1) (mem_Ioi.2 ha) hk.2.le)
  simp only [hf] at this; linarith

/-- For a Gamma `G(d) ≤ -1 - log d`, so that its ceiling, `N G(S / N) + N log b - b E` and a constant with `S ≥ A + b T > 0`, is at most a constant and what `service_half_line_right` bounds. -/
theorem service_half_line_right_gamma {N A T E S b : ℝ} (hN : 0 < N) (hS : 0 < A + b * T) (h : A + b * T ≤ S) : (∀ d, 0 < d → topOf d ≤ -1 - log d) ∧ N * topOf (S / N) + N * log b - b * E ≤ N * log N - N + (-N * log (A + b * T) + N * log b - b * E) := by
  have one : ∀ d, 0 < d → topOf d ≤ -1 - log d := fun d hd => by
    obtain ⟨al, hal, e⟩ := topOf_eq hd
    have h1 := log_factorial hal
    rw [Gamma_add_one hal.ne', log_mul hal.ne' (Gamma_pos_of_pos hal).ne'] at h1
    have h2 := log_le_sub_one_of_pos (mul_pos hal hd)
    rw [log_mul hal.ne' hd.ne'] at h2
    rw [e]; unfold rise; linarith
  refine ⟨one, ?_⟩
  have Sp : 0 < S := hS.trans_le h
  have h1 := mul_le_mul_of_nonneg_left (one _ (div_pos Sp hN)) hN.le
  have h2 := mul_le_mul_of_nonneg_left (log_le_log hS h) hN.le
  rw [log_div Sp.ne' hN.ne'] at h1
  linarith

/-- The same end where no failure has a known age, with a pair of touches: both `S` are at least `A + b T` with `T ≥ 0`, so at least what that is at `b₀`; and what the pair proves falls as either `S` rises. -/
theorem service_half_line_right_pair {B1 B2 A1 T1 A2 T2 S1 S2 b0 b : ℝ} (hB : B1 ≤ B2) (hb : b0 ≤ b) (hT1 : 0 ≤ T1) (hT2 : 0 ≤ T2) (h2 : 0 < A2 + b0 * T2) (hS1 : A1 + b * T1 ≤ S1) (hS2 : A2 + b * T2 ≤ S2) :
    0 < S2 ∧ B1 + max (-S1) 0 / (max (-S1) 0 + S2) * (B2 - B1) ≤ B1 + max (-(A1 + b0 * T1)) 0 / (max (-(A1 + b0 * T1)) 0 + (A2 + b0 * T2)) * (B2 - B1) := by
  have a1 := mul_le_mul_of_nonneg_right hb hT1
  have a2 := mul_le_mul_of_nonneg_right hb hT2
  have p2 : 0 < S2 := by linarith
  refine ⟨p2, ?_⟩
  have u0 : 0 ≤ max (-S1) 0 := le_max_right _ _
  have uu : max (-S1) 0 ≤ max (-(A1 + b0 * T1)) 0 := max_le_max (by linarith) le_rfl
  have : max (-S1) 0 / (max (-S1) 0 + S2) ≤ max (-(A1 + b0 * T1)) 0 / (max (-(A1 + b0 * T1)) 0 + (A2 + b0 * T2)) := by
    rw [div_le_div_iff₀ (by linarith) (by linarith)]
    have q1 := mul_le_mul uu (show A2 + b0 * T2 ≤ S2 by linarith) h2.le (u0.trans uu)
    nlinarith
  have := mul_le_mul_of_nonneg_right this (sub_nonneg.2 hB)
  linarith

/-! ## A power rate with `θ` held, `p → ∞` -/

section Power

/-- The log age of a list of gaps at the power `p`, and the log of the rate at the time `s` since a service. -/
noncomputable def powerAge (g : List ℝ) (th p : ℝ) : ℝ := log (g.map fun x => x * (1 + (x / th) ^ p / (p + 1))).sum
noncomputable def powerRate (s th p : ℝ) : ℝ := log (1 + (s / th) ^ p)

lemma power_sum_pos {g : List ℝ} (h0 : g ≠ []) (hg : ∀ x ∈ g, 0 < x) {th p : ℝ} (ht : 0 < th) (hp : 0 ≤ p) : 0 < (g.map fun x => x * (1 + (x / th) ^ p / (p + 1))).sum := by
  refine List.sum_pos _ (fun y hy => ?_) (by simpa using h0)
  obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
  have := hg x hx; positivity

variable {g : List ℝ} (h0 : g ≠ []) (hg : ∀ x ∈ g, 0 < x) {th p0 p : ℝ} (ht : 0 < th) (hp0 : 0 ≤ p0) (hp : p0 ≤ p)
include h0 hg ht hp0 hp

/-- "`p → ∞`", the first way: no gap is longer than `θ`. Then the ages fall back to those of no effect, and are between those and what they are at `p₀`. -/
theorem power_age_falls_back (hle : ∀ x ∈ g, x ≤ th) : log g.sum ≤ powerAge g th p ∧ powerAge g th p ≤ powerAge g th p0 := by
  have hp1 := hp0.trans hp
  refine ⟨log_le_log (List.sum_pos g hg h0) ?_, log_le_log (power_sum_pos h0 hg ht hp1) (List.sum_le_sum fun x hx => ?_)⟩
  · calc g.sum = (g.map fun x => x).sum := by simp
      _ ≤ _ := List.sum_le_sum fun x hx => by
        have h1 := hg x hx
        have : 0 ≤ (x / th) ^ p / (p + 1) := by positivity
        nlinarith
  · have h1 := hg x hx
    have h2 : (x / th) ^ p ≤ (x / th) ^ p0 := rpow_le_rpow_of_exponent_ge (div_pos h1 ht) ((div_le_one ht).2 (hle x hx)) hp
    have h3 : (x / th) ^ p / (p + 1) ≤ (x / th) ^ p0 / (p0 + 1) := div_le_div₀ (rpow_nonneg (div_pos h1 ht).le _) h2 (by linarith) (by linarith)
    exact mul_le_mul_of_nonneg_left (by linarith) h1.le

/-- The second way: whatever the gaps, the log age rises from `p₀` on by at least its slope there, and by at most `log(m / θ)` for each unit of `p`, `m` the longest gap (0 if that is below 0). -/
theorem power_age_rises {d st : ℝ} (hd : HasDerivWithinAt (powerAge g th) d (Ici p0) p0) (hst : 0 ≤ st) (hm : ∀ x ∈ g, log (x / th) ≤ st) :
    d * (p - p0) ≤ powerAge g th p - powerAge g th p0 ∧ powerAge g th p - powerAge g th p0 ≤ st * (p - p0) := by
  have hp1 := hp0.trans hp
  constructor
  · -- it bends up
    have conv : ConvexOn ℝ (Ici 0) (powerAge g th) := by
      haveI : Nonempty (Fin g.length) := ⟨⟨0, List.length_pos_iff.2 h0⟩⟩
      refine (Surpyval.EquivalenceRange.power_age_bends_up (g := fun j : Fin g.length => g[j]) (fun j => hg _ (List.getElem_mem _)) ht).congr fun p _ => ?_
      simp only [powerAge]; congr 1
      rw [← List.sum_ofFn]; congr 1
      refine List.ext_getElem (by simp) fun i h1 h2 => by simp
    rcases hp.eq_or_lt with h | h
    · rw [h]; simp
    · have h1 : d ≤ slope (powerAge g th) p0 p := by
        have h3 := (hasDerivWithinAt_iff_tendsto_slope' (notMem_Ioi.2 le_rfl)).1 (hasDerivWithinAt_Ioi_iff_Ici.2 hd)
        refine le_of_tendsto h3 ?_
        filter_upwards [nhdsWithin_le_nhds (gt_mem_nhds h), self_mem_nhdsWithin] with y hy hy2
        have hy0 : p0 < y := hy2
        rw [slope_def_field, slope_def_field]
        exact conv.secant_mono (a := p0) hp0 (mem_Ici.2 (hp0.trans hy0.le)) (mem_Ici.2 hp1) hy0.ne' h.ne' hy.le
      rw [slope_def_field, le_div_iff₀ (sub_pos.2 h)] at h1; exact h1
  · have q0 := power_sum_pos h0 hg ht hp0
    have q1 := power_sum_pos h0 hg ht hp1
    have h1 : (g.map fun x => x * (1 + (x / th) ^ p / (p + 1))).sum ≤ exp (st * (p - p0)) * (g.map fun x => x * (1 + (x / th) ^ p0 / (p0 + 1))).sum := by
      rw [← List.sum_map_mul_left]
      refine List.sum_le_sum fun x hx => ?_
      have hx0 := hg x hx
      have hr := div_pos hx0 ht
      have e1 : 1 ≤ exp (st * (p - p0)) := one_le_exp (mul_nonneg hst (sub_nonneg.2 hp))
      have e2 : (x / th) ^ p ≤ exp (st * (p - p0)) * (x / th) ^ p0 := by
        rw [rpow_def_of_pos hr, rpow_def_of_pos hr, ← exp_add, exp_le_exp]
        have := mul_le_mul_of_nonneg_right (hm x hx) (sub_nonneg.2 hp); linarith
      have e3 : (x / th) ^ p / (p + 1) ≤ exp (st * (p - p0)) * ((x / th) ^ p0 / (p0 + 1)) := by
        rw [← mul_div_assoc]; exact div_le_div₀ (by positivity) e2 (by linarith) (by linarith)
      rw [mul_left_comm]
      exact mul_le_mul_of_nonneg_left (by linarith) hx0.le
    have h2 := log_le_log q1 h1
    rw [log_mul (exp_pos _).ne' q0.ne', log_exp] at h2
    unfold powerAge; linarith

omit h0 hg hp0 in
/-- The log of a rate falls if the failure came before `θ`, and rises by at most `log(s / θ)` for each unit of `p` if not. -/
theorem power_rate_rises {s : ℝ} (hs : 0 < s) : powerRate s th p - powerRate s th p0 ≤ max (log (s / th)) 0 * (p - p0) := by
  have hr := div_pos hs ht
  have h1 : 1 + (s / th) ^ p ≤ exp (max (log (s / th)) 0 * (p - p0)) * (1 + (s / th) ^ p0) := by
    have e1 : 1 ≤ exp (max (log (s / th)) 0 * (p - p0)) := one_le_exp (mul_nonneg (le_max_right _ _) (sub_nonneg.2 hp))
    have e2 : (s / th) ^ p ≤ exp (max (log (s / th)) 0 * (p - p0)) * (s / th) ^ p0 := by
      rw [rpow_def_of_pos hr, rpow_def_of_pos hr, ← exp_add, exp_le_exp]
      have := mul_le_mul_of_nonneg_right (le_max_left (log (s / th)) 0) (sub_nonneg.2 hp); linarith
    linarith
  have h2 := log_le_log (by positivity) h1
  rw [log_mul (exp_pos _).ne' (by positivity), log_exp] at h2
  unfold powerRate; linarith

end Power

/-- "`p → ∞`" with `θ` held, equivalence_ageing.rst. (a) If no gap is longer than `θ`, `S(p) = Σ w y` is at least a number and the known term `C` at most one, both had from `p₀` and from the ages without effect. (b) If not: where `Σ min(w y', w steepest)` is not below 0 `S` does not fall from `p₀` on, and where
`Σ n (max(log(s / θ), 0) - y')` is not above 0 `C` does not rise. -/
theorem power_half_line {ι : Type*} [Fintype ι] {g : ι → List ℝ} (h0 : ∀ i, g i ≠ []) (hg : ∀ i, ∀ x ∈ g i, 0 < x) {th p0 p : ℝ} (ht : 0 < th) (hp0 : 0 ≤ p0) (hp : p0 ≤ p) {w q : ι → ℝ} (hq : ∀ i, 0 ≤ q i) {s : ι → ℝ} (hs : ∀ i, 0 < s i) :
    let S := fun p => ∑ i, w i * powerAge (g i) th p
    let C := fun p => ∑ i, q i * (powerRate (s i) th p - powerAge (g i) th p)
    ((∀ i, ∀ x ∈ g i, x ≤ th) → (∀ i, q i = 0 ∨ s i ≤ th) → ∑ i, min (w i * powerAge (g i) th p0) (w i * log (g i).sum) ≤ S p ∧ C p ≤ C p0 + ∑ i, q i * (powerAge (g i) th p0 - log (g i).sum)) ∧
      ∀ d st : ι → ℝ, (∀ i, HasDerivWithinAt (powerAge (g i) th) (d i) (Ici p0) p0) → (∀ i, 0 ≤ st i) → (∀ i, ∀ x ∈ g i, log (x / th) ≤ st i) →
        (0 ≤ ∑ i, min (w i * d i) (w i * st i) → S p0 ≤ S p) ∧ (∑ i, q i * (max (log (s i / th)) 0 - d i) ≤ 0 → C p ≤ C p0) := by
  intro S C
  have hd : 0 ≤ p - p0 := sub_nonneg.2 hp
  constructor
  · intro hle hsle
    refine ⟨Finset.sum_le_sum fun i _ => ?_, ?_⟩
    · obtain ⟨a1, a2⟩ := power_age_falls_back (h0 i) (hg i) ht hp0 hp (hle i)
      rcases le_total 0 (w i) with h | h
      · exact (min_le_right _ _).trans (mul_le_mul_of_nonneg_left a1 h)
      · exact (min_le_left _ _).trans (mul_le_mul_of_nonpos_left a2 h)
    · simp only [C]
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun i _ => ?_
      obtain ⟨a1, a2⟩ := power_age_falls_back (h0 i) (hg i) ht hp0 hp (hle i)
      rcases hsle i with h | h
      · simp [h]
      · have a3 := power_rate_rises (p0 := p0) (p := p) ht hp (hs i)
        rw [max_eq_right (log_nonpos (div_pos (hs i) ht).le ((div_le_one ht).2 h)), zero_mul] at a3
        rw [← mul_add]; exact mul_le_mul_of_nonneg_left (by linarith) (hq i)
  · intro d st hder hst hm
    have a := fun i => power_age_rises (h0 i) (hg i) ht hp0 hp (hder i) (hst i) (hm i)
    constructor
    · intro h
      have h1 : S p0 + (∑ i, min (w i * d i) (w i * st i)) * (p - p0) ≤ S p := by
        simp only [S]
        rw [Finset.sum_mul, ← Finset.sum_add_distrib]
        refine Finset.sum_le_sum fun i _ => ?_
        rcases le_total 0 (w i) with hw | hw
        · have := mul_le_mul_of_nonneg_left (a i).1 hw
          have := mul_le_mul_of_nonneg_right (min_le_left (w i * d i) (w i * st i)) hd; linarith
        · have := mul_le_mul_of_nonpos_left (a i).2 hw
          have := mul_le_mul_of_nonneg_right (min_le_right (w i * d i) (w i * st i)) hd; linarith
      have := mul_nonneg h hd; linarith
    · intro h
      have h1 : C p ≤ C p0 + (∑ i, q i * (max (log (s i / th)) 0 - d i)) * (p - p0) := by
        simp only [C]
        rw [Finset.sum_mul, ← Finset.sum_add_distrib]
        refine Finset.sum_le_sum fun i _ => ?_
        have := mul_le_mul_of_nonneg_left (sub_le_sub (power_rate_rises (p0 := p0) (p := p) ht hp (hs i)) (a i).1) (hq i)
        linarith
      have := mul_nonpos_of_nonpos_of_nonneg h hd; linarith

/-! ## Ageing since a service, `b → -∞` -/

/-- "`b → -∞`", equivalence_ageing.rst, with `b = -c`: `log (c v)` rises with `c`, to the log of the number of gaps. -/
theorem service_age_far_left {g : List ℝ} (h0 : g ≠ []) (hg : ∀ x ∈ g, 0 < x) {c0 c : ℝ} (hc0 : 0 < c0) (hc : c0 ≤ c) :
    log (effAge g (-c0)) + log c0 ≤ log (effAge g (-c)) + log c ∧ log (effAge g (-c)) + log c ≤ log g.length := by
  have e : ∀ {c : ℝ}, 0 < c → c * effAge g (-c) = (g.map fun x => 1 - exp (-(c * x))).sum := fun {c} hc => by
    rw [effAge_eq g (neg_ne_zero.2 hc.ne'), ← List.sum_map_mul_left]; congr 1
    refine List.map_congr_left fun x _ => ?_
    rw [neg_mul]; field_simp; ring
  have hc1 := hc0.trans_le hc
  have p := fun c => effAge_pos h0 hg (-c)
  rw [add_comm (log (effAge g (-c0))), add_comm (log (effAge g (-c))), ← log_mul hc0.ne' (p c0).ne', ← log_mul hc1.ne' (p c).ne']
  refine ⟨log_le_log (mul_pos hc0 (p c0)) ?_, log_le_log (mul_pos hc1 (p c)) ?_⟩
  · rw [e hc0, e hc1]
    exact List.sum_le_sum fun x hx => sub_le_sub_left (exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_right hc (hg x hx).le))) _
  · rw [e hc1]
    have := List.sum_le_sum (l := g) (f := fun x => 1 - exp (-(c * x))) (g := fun _ => (1 : ℝ)) fun x _ => by linarith [exp_pos (-(c * x))]
    simpa using this

/-- And the known term falls from where `|b| Σ n s ≥ N`. -/
theorem service_half_line_left {N s c0 c : ℝ} (hN : 0 ≤ N) (hc0 : 0 < c0) (h : N ≤ c0 * s) (hc : c0 ≤ c) : N * log c - c * s ≤ N * log c0 - c0 * s := by
  have h1 := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos (hc0.trans_le hc) hc0)) hN
  rw [log_div (hc0.trans_le hc).ne' hc0.ne'] at h1
  have h2 : N * (c / c0 - 1) = N / c0 * (c - c0) := by field_simp
  have h3 : N / c0 ≤ s := (div_le_iff₀ hc0).2 (by linarith)
  have h4 := mul_le_mul_of_nonneg_right h3 (sub_nonneg.2 hc)
  linarith

/-! ## Late entry: the large and the small shapes -/

section Shapes

variable {ι : Type*} [Fintype ι]

/-- What a unit adds to `W`: `age ^ β`, less that at its entry if it came late. `y` and `lam` are the logs of the two ages. -/
noncomputable def unitW (b y : ℝ) : Option ℝ → ℝ
  | none => exp (b * y)
  | some l => exp (b * y) - exp (b * l)

/-- Each came under watch before what is known of it. -/
def Came (y : ℝ) : Option ℝ → Prop
  | none => True
  | some l => l < y

lemma unitW_nonneg {b y : ℝ} (hb : 0 < b) {l : Option ℝ} (h : Came y l) : 0 ≤ unitW b y l := by
  cases l with
  | none => exact (exp_pos _).le
  | some l => exact sub_nonneg.2 (exp_le_exp.2 (mul_le_mul_of_nonneg_left (le_of_lt h) hb.le))

/-- The rest of a unit's part at the shapes from `β₂` on. -/
noncomputable def kept (b2 y : ℝ) : Option ℝ → ℝ
  | none => 1
  | some l => 1 - exp (-(b2 * (y - l)))

/-- After Theorem 14 of equivalence_ageing.rst, "shapes above some `β₂`": with `j` any unit, `W` is at least its part, so that `P ≤ N log β - β g + ...`, `g = N y_j - Σ n y` over the failures; and with `g > 0` that falls from `β = N / g` on. (`g > 0` for the oldest unit if some failure is
younger than it.) -/
theorem late_entry_large_shapes {n y f : ι → ℝ} {lam : ι → Option ℝ} (hn : ∀ i, 0 < n i) (hc : ∀ i, Came (y i) (lam i)) (hf : ∀ i, 0 ≤ f i) (j : ι) {C b2 b : ℝ} (h2 : 0 < b2) (hb : b2 ≤ b) :
    let N := ∑ i, n i * f i
    let g := N * y j - ∑ i, n i * f i * y i
    let W := fun b => ∑ i, n i * unitW b (y i) (lam i)
    n j * kept b2 (y j) (lam j) * exp (b * y j) ≤ W b ∧ 0 < W b ∧ N * log b + b * (∑ i, n i * f i * y i) + C - N * log (W b) ≤ N * log b - b * g + C - N * log (n j * kept b2 (y j) (lam j)) ∧
      (0 < g → N / g ≤ b2 → N * log b - b * g ≤ N * log b2 - b2 * g) := by
  intro N g W
  have hb0 := h2.trans_le hb
  have hN : 0 ≤ N := Finset.sum_nonneg fun i _ => mul_nonneg (hn i).le (hf i)
  have k0 : 0 < kept b2 (y j) (lam j) := by
    have := hc j
    cases hl : lam j with
    | none => exact one_pos
    | some l =>
      rw [hl] at this
      have h3 := mul_pos h2 (sub_pos.2 (this : l < y j))
      have : exp (-(b2 * (y j - l))) < 1 := exp_lt_one_iff.2 (by linarith)
      simp only [kept]; linarith
  have one : n j * kept b2 (y j) (lam j) * exp (b * y j) ≤ n j * unitW b (y j) (lam j) := by
    rw [mul_assoc]
    refine mul_le_mul_of_nonneg_left ?_ (hn j).le
    have := hc j
    cases hl : lam j with
    | none => simp [kept, unitW]
    | some l =>
      rw [hl] at this
      simp only [kept, unitW]
      have h3 : exp (b * l) = exp (-(b * (y j - l))) * exp (b * y j) := by rw [← exp_add]; congr 1; ring
      have h4 : exp (-(b * (y j - l))) ≤ exp (-(b2 * (y j - l))) := exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_right hb (sub_nonneg.2 (le_of_lt this))))
      rw [h3]; nlinarith [exp_pos (b * y j)]
  have hW : n j * kept b2 (y j) (lam j) * exp (b * y j) ≤ W b := one.trans (Finset.single_le_sum (f := fun i => n i * unitW b (y i) (lam i)) (fun i _ => mul_nonneg (hn i).le (unitW_nonneg hb0 (hc i))) (Finset.mem_univ j))
  have p : 0 < n j * kept b2 (y j) (lam j) := mul_pos (hn j) k0
  refine ⟨hW, (mul_pos p (exp_pos _)).trans_le hW, ?_, fun hg hNg => ?_⟩
  · have h3 := log_le_log (mul_pos p (exp_pos _)) hW
    rw [log_mul p.ne' (exp_pos _).ne', log_exp] at h3
    have := mul_le_mul_of_nonneg_left h3 hN
    simp only [g]; linarith
  · exact service_half_line_left hN h2 (by rw [div_le_iff₀ hg] at hNg; linarith) hb

/-- After Theorem 14, "below some `β₁`": `W` is at least the sum of `n e^(-β₁ y⁻)` over the units seen from new; and if there are none, at least `β Σ n (y - λ) e^(-β₁ λ⁻)`, whose `β` takes `N log β` away. -/
theorem late_entry_small_shapes {n y : ι → ℝ} {lam : ι → Option ℝ} (hn : ∀ i, 0 < n i) (hc : ∀ i, Came (y i) (lam i)) {b1 b : ℝ} (hb0 : 0 < b) (hb : b ≤ b1) :
    ∑ i, n i * (match lam i with | none => exp (-(b1 * max (-y i) 0)) | some _ => 0) ≤ ∑ i, n i * unitW b (y i) (lam i) ∧
      b * ∑ i, n i * (match lam i with | none => 0 | some l => (y i - l) * exp (-(b1 * max (-l) 0))) ≤ ∑ i, n i * unitW b (y i) (lam i) := by
  have small : ∀ v : ℝ, exp (-(b1 * max (-v) 0)) ≤ exp (b * v) := fun v => by
    rw [exp_le_exp]
    rcases le_total 0 v with h | h
    · rw [max_eq_right (by linarith)]; have := mul_nonneg hb0.le h; linarith
    · rw [max_eq_left (by linarith)]; have := mul_le_mul_of_nonneg_right hb (by linarith : 0 ≤ -v); linarith
  constructor
  · refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hn i).le
    have := unitW_nonneg hb0 (hc i)
    cases hl : lam i with
    | none => exact small _
    | some l => rw [hl] at this; exact this
  · rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [mul_left_comm]
    refine mul_le_mul_of_nonneg_left ?_ (hn i).le
    have h1 := hc i
    cases hl : lam i with
    | none => simp only [mul_zero, unitW]; exact (exp_pos _).le
    | some l =>
      rw [hl] at h1
      have h1 : l < y i := h1
      simp only [unitW]
      -- `e^(β y) - e^(β λ) ≥ e^(β λ) β (y - λ)`
      have h2 := add_one_le_exp (b * (y i - l))
      have h3 : exp (b * y i) = exp (b * l) * exp (b * (y i - l)) := by rw [← exp_add]; congr 1; ring
      have h4 : exp (b * l) * (b * (y i - l)) ≤ exp (b * y i) - exp (b * l) := by rw [h3]; have := mul_le_mul_of_nonneg_left h2 (exp_pos (b * l)).le; linarith
      have h5 : exp (-(b1 * max (-l) 0)) * (b * (y i - l)) ≤ exp (b * l) * (b * (y i - l)) := mul_le_mul_of_nonneg_right (small l) (mul_nonneg hb0.le (sub_nonneg.2 h1.le))
      calc b * ((y i - l) * exp (-(b1 * max (-l) 0))) = exp (-(b1 * max (-l) 0)) * (b * (y i - l)) := by ring
        _ ≤ _ := h5.trans h4

end Shapes

end Surpyval.EquivalenceHalfLines

#print axioms Surpyval.EquivalenceHalfLines.gamma_ceiling_bends_up
#print axioms Surpyval.EquivalenceHalfLines.equivalence_none_at_edge
#print axioms Surpyval.EquivalenceHalfLines.equivalence_edge_unseen
#print axioms Surpyval.EquivalenceHalfLines.two_clocks_half_line
#print axioms Surpyval.EquivalenceHalfLines.service_age_far
#print axioms Surpyval.EquivalenceHalfLines.service_half_line_right
#print axioms Surpyval.EquivalenceHalfLines.service_half_line_right_exponential
#print axioms Surpyval.EquivalenceHalfLines.service_half_line_right_gamma
#print axioms Surpyval.EquivalenceHalfLines.service_half_line_right_pair
#print axioms Surpyval.EquivalenceHalfLines.service_age_far_left
#print axioms Surpyval.EquivalenceHalfLines.service_half_line_left
#print axioms Surpyval.EquivalenceHalfLines.late_entry_large_shapes
#print axioms Surpyval.EquivalenceHalfLines.late_entry_small_shapes
#print axioms Surpyval.EquivalenceHalfLines.power_half_line
