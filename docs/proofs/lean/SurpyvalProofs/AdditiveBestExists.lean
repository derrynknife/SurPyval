import SurpyvalProofs.AdditiveBalance

/-!
# Additive hazards: when there is a highest point, for a place and a spread

Step 2 of Theorem A3 of `docs/proofs/additive_distributional.rst`, and the theorem for the six laws with a place and a spread (`additive_best_exists`). The place is given here by `z1`, what `z = s (y - m)` is at the last age of the first
balance, and `s` by its log.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveBestExists

open Surpyval.AdditiveDefinitions Surpyval.AdditiveNoLimit Surpyval.AdditiveCompact Surpyval.AdditiveBalance

/-! ## The two kinds of laws -/

/-- `e ^ z` for the cumulative hazard. -/
def IsExp (L : Law) : Prop := L = .weibull ∨ L = .gumbel

/-- What the four other laws have in common: the log of the hazard is at most `log (1 + z⁺)`, and the cumulative hazard at least `z - 1`. -/
lemma soft {L : Law} (hL : ¬ IsExp L) (z : ℝ) : log (L.g z) ≤ log (1 + max z 0) ∧ z - 1 ≤ L.G z := by
  have h0 : (0 : ℝ) ≤ max z 0 := le_max_right _ _
  have hl : log (exp z / (1 + exp z)) ≤ log (1 + max z 0) := by
    have := (Law.facts_logistic z).1
    exact log_le_log (by positivity) (by linarith)
  have hl2 : z - 1 ≤ log (1 + exp z) := by linarith [(Law.facts_logistic z).2.2]
  have hn : log (hazN z) ≤ log (1 + max z 0) := log_le_log (hazN_pos z) (Law.facts_normal z).1
  have hn2 : z - 1 ≤ -log (tailN z / allArea) := by
    rcases le_total 0 z with h | h
    · have := (Law.facts_normal z).2.2 h; nlinarith [sq_nonneg (z - 1)]
    · have := Law.normal.G_pos z
      simp only [Law.G] at this; linarith
  cases L
  · exact absurd (Or.inl rfl) hL
  · exact absurd (Or.inr rfl) hL
  · exact ⟨hl, hl2⟩
  · exact ⟨hl, hl2⟩
  · exact ⟨hn, hn2⟩
  · exact ⟨hn, hn2⟩

lemma isExp_facts {L : Law} (hL : IsExp L) (z : ℝ) : log (L.g z) = z ∧ L.G z = exp z := by
  rcases hL with rfl | rfl <;> exact ⟨log_exp z, rfl⟩

/-- A line less a share of `e ^ u` is bounded. -/
lemma line_exp (N : ℝ) {κ : ℝ} (hN : 0 ≤ N) (hκ : 0 < κ) : ∃ c, ∀ u : ℝ, N * max u 0 - κ * exp u ≤ c := by
  refine ⟨N * |log (N / κ + 1)| + N, fun u => ?_⟩
  have h0 := abs_nonneg (log (N / κ + 1))
  rcases le_total u 0 with h | h
  · rw [max_eq_right h, mul_zero, zero_sub]
    have := mul_pos hκ (exp_pos u); have := mul_nonneg hN h0; linarith
  · rw [max_eq_left h]
    have h1 := log_le_sub_one_of_pos (show 0 < exp u / (N / κ + 1) by positivity)
    rw [log_div (exp_ne_zero u) (by positivity), log_exp] at h1
    have h2 : N * (exp u / (N / κ + 1)) ≤ κ * exp u := by
      have : N * (exp u / (N / κ + 1)) = κ * exp u * (N / (N + κ)) := by field_simp
      rw [this]
      exact mul_le_of_le_one_right (mul_pos hκ (exp_pos u)).le (by rw [div_le_one (by linarith)]; linarith)
    have h3 := mul_le_mul_of_nonneg_left h1 hN
    have h4 := mul_le_mul_of_nonneg_left (le_abs_self (log (N / κ + 1))) hN
    linarith

variable {ι : Type*} [Fintype ι] {p : ℕ}

section Law

variable (L : Law) {F : Finset ι} {n d j : ι → ℝ} {κ e : ℝ}

/-- The sum over the failures of the page, less the share of the last cumulative hazard: `z1` and the log `σ` of `s` in the place of the place and the spread; `d` are the distances of the ages from the first balance's last, and `e` that of the second's. -/
noncomputable def tail (F : Finset ι) (n d j : ι → ℝ) (κ e z1 σ : ℝ) : ℝ := ∑ i ∈ F, n i * max (σ + log (L.g (z1 + exp σ * d i)) + j i) 0 - κ * L.G (z1 + exp σ * e)

variable (hn : ∀ i ∈ F, 0 < n i) (hκ : 0 < κ) (hlast : IsExp L → ∀ i ∈ F, d i ≤ e)
include hn hκ hlast

/-- With `z1 ≤ 0` that sum is at most a few logs of `s`. -/
lemma tail_left : ∃ c, 0 ≤ c ∧ ∀ z1 σ, z1 ≤ 0 → tail L F n d j κ e z1 σ ≤ c + c * (|σ| + log (1 + exp σ)) := by
  classical
  set N := ∑ i ∈ F, n i with hN
  have hN0 : 0 ≤ N := Finset.sum_nonneg fun i hi => (hn i hi).le
  set J := ∑ i ∈ F, |j i| with hJ
  have hJi : ∀ i ∈ F, |j i| ≤ J := fun i hi => Finset.single_le_sum (f := fun i => |j i|) (fun i _ => abs_nonneg _) hi
  have hJ0 : 0 ≤ J := Finset.sum_nonneg fun i _ => abs_nonneg _
  by_cases hL : IsExp L
  · obtain ⟨c, hc⟩ := line_exp N hN0 hκ
    refine ⟨N + N * J + |c|, by positivity, fun z1 σ hz => ?_⟩
    have h1 : ∀ i ∈ F, n i * max (σ + log (L.g (z1 + exp σ * d i)) + j i) 0 ≤ n i * (|σ| + J + max (z1 + exp σ * e) 0) := fun i hi => by
      refine mul_le_mul_of_nonneg_left (max_le ?_ (by positivity)) (hn i hi).le
      rw [(isExp_facts hL _).1]
      have := mul_le_mul_of_nonneg_left (hlast hL i hi) (exp_pos σ).le
      linarith [le_abs_self σ, le_abs_self (j i), hJi i hi, le_max_left (z1 + exp σ * e) 0]
    have h2 := Finset.sum_le_sum h1
    rw [← Finset.sum_mul] at h2
    have h3 := hc (z1 + exp σ * e)
    unfold tail
    rw [(isExp_facts hL _).2]
    have h4 : 0 ≤ log (1 + exp σ) := log_nonneg (by linarith [exp_pos σ])
    have h5 := le_abs_self c
    have h6 : 0 ≤ (N * J + |c|) * |σ| := by positivity
    have h7 : 0 ≤ (N + N * J + |c|) * log (1 + exp σ) := by positivity
    nlinarith
  · set Δ := 1 + ∑ i ∈ F, |d i| with hΔ
    have hΔ1 : 1 ≤ Δ := by have : 0 ≤ ∑ i ∈ F, |d i| := Finset.sum_nonneg fun i _ => abs_nonneg _; linarith
    have hΔi : ∀ i ∈ F, |d i| ≤ Δ := fun i hi => by have := Finset.single_le_sum (f := fun i => |d i|) (fun i _ => abs_nonneg _) hi; linarith
    refine ⟨N + N * (J + log Δ), by have := log_nonneg hΔ1; positivity, fun z1 σ hz => ?_⟩
    have hl0 : 0 ≤ log (1 + exp σ) := log_nonneg (by linarith [exp_pos σ])
    have h1 : ∀ i ∈ F, n i * max (σ + log (L.g (z1 + exp σ * d i)) + j i) 0 ≤ n i * (|σ| + log (1 + exp σ) + (J + log Δ)) := fun i hi => by
      have hlΔ := log_nonneg hΔ1
      refine mul_le_mul_of_nonneg_left (max_le ?_ (by positivity)) (hn i hi).le
      have h2 := (soft hL (z1 + exp σ * d i)).1
      have h3 : log (1 + max (z1 + exp σ * d i) 0) ≤ log Δ + log (1 + exp σ) := by
        rw [← log_mul (by linarith) (by positivity)]
        refine log_le_log (by positivity) ?_
        have h4 : max (z1 + exp σ * d i) 0 ≤ exp σ * Δ := max_le (by
          have := mul_le_mul_of_nonneg_left ((le_abs_self (d i)).trans (hΔi i hi)) (exp_pos σ).le; linarith) (by positivity)
        nlinarith [exp_pos σ]
      linarith [le_abs_self σ, le_abs_self (j i), hJi i hi]
    have h2 := Finset.sum_le_sum h1
    rw [← Finset.sum_mul] at h2
    have h3 := mul_pos hκ (L.G_pos (z1 + exp σ * e))
    unfold tail
    have hlΔ := log_nonneg hΔ1
    have h6 : 0 ≤ (N * (J + log Δ)) * (|σ| + log (1 + exp σ)) := by positivity
    nlinarith

/-- Far to the right, where `s` is at most a share of the last `z`, it goes to minus infinity, also with what the failure of the first balance adds. -/
lemma tail_right (he : 0 ≤ e) (K : ℝ) (hK : 0 < K) {m : ℝ} (hm : 0 ≤ m) : ∃ Ψ : ℝ → ℝ, Tendsto Ψ atTop atBot ∧ ∀ z1 σ, 1 ≤ z1 + exp σ * e → exp σ ≤ K * (z1 + exp σ * e) →
    tail L F n d j κ e z1 σ + m * (σ + log (L.g z1)) ≤ Ψ (z1 + exp σ * e) := by
  classical
  set N := ∑ i ∈ F, n i with hN
  have hN0 : 0 ≤ N := Finset.sum_nonneg fun i hi => (hn i hi).le
  set J := ∑ i ∈ F, |j i| with hJ
  have hJi : ∀ i ∈ F, |j i| ≤ J := fun i hi => Finset.single_le_sum (f := fun i => |j i|) (fun i _ => abs_nonneg _) hi
  have hJ0 : 0 ≤ J := Finset.sum_nonneg fun i _ => abs_nonneg _
  have hσ : ∀ u σ : ℝ, 1 ≤ u → exp σ ≤ K * u → σ ≤ |log K| + log u := fun u σ hu h => by
    have := log_le_log (exp_pos σ) h
    rw [log_exp, log_mul hK.ne' (by linarith)] at this
    linarith [le_abs_self (log K)]
  by_cases hL : IsExp L
  · refine ⟨fun u => (N + m) * (|log K| + J) + (N + m) * 2 * u - κ * exp u, ?_, fun z1 σ hu hs => ?_⟩
    · have h1 : Tendsto (fun u : ℝ => u * ((N + m) * 2 - κ * (exp u / u))) atTop atBot := by
        have h2 : Tendsto (fun u : ℝ => exp u / u) atTop atTop := by simpa using tendsto_exp_div_pow_atTop 1
        have h3 : Tendsto (fun u : ℝ => (N + m) * 2 - κ * (exp u / u)) atTop atBot := by
          have := tendsto_neg_atTop_atBot.comp (h2.const_mul_atTop hκ)
          exact (tendsto_atBot_add_const_left _ ((N + m) * 2) this).congr fun u => by simp only [Function.comp]; ring
        exact tendsto_id.atTop_mul_atBot₀ h3
      refine (tendsto_atBot_add_const_left _ ((N + m) * (|log K| + J)) h1).congr' ?_
      filter_upwards [eventually_gt_atTop 0] with u hu
      field_simp; ring
    · set u := z1 + exp σ * e with hudef
      have h0 := hσ u σ hu hs
      have hlu : log u ≤ u - 1 := log_le_sub_one_of_pos (by linarith)
      have hz1 : z1 ≤ u := by have := mul_nonneg (exp_pos σ).le he; linarith
      have h1 : ∀ i ∈ F, n i * max (σ + log (L.g (z1 + exp σ * d i)) + j i) 0 ≤ n i * (|log K| + J + 2 * u) := fun i hi => by
        refine mul_le_mul_of_nonneg_left (max_le ?_ (by positivity)) (hn i hi).le
        rw [(isExp_facts hL _).1]
        have := mul_le_mul_of_nonneg_left (hlast hL i hi) (exp_pos σ).le
        linarith [le_abs_self (j i), hJi i hi]
      have h2 := Finset.sum_le_sum h1
      rw [← Finset.sum_mul] at h2
      have h3 : m * (σ + log (L.g z1)) ≤ m * (|log K| + J + 2 * u) := by
        rw [(isExp_facts hL _).1]; exact mul_le_mul_of_nonneg_left (by linarith) hm
      unfold tail
      rw [← hudef, (isExp_facts hL _).2]
      linarith
  · set Δ := 1 + ∑ i ∈ F, |d i| with hΔ
    have hΔ1 : 1 ≤ Δ := by have : 0 ≤ ∑ i ∈ F, |d i| := Finset.sum_nonneg fun i _ => abs_nonneg _; linarith
    have hΔi : ∀ i ∈ F, |d i| ≤ Δ := fun i hi => by have := Finset.single_le_sum (f := fun i => |d i|) (fun i _ => abs_nonneg _) hi; linarith
    set A := |log K| + J + log (2 + K * Δ) with hA
    have hKΔ : 0 < K * Δ := by positivity
    have hA0 : 0 ≤ log (2 + K * Δ) := log_nonneg (by linarith)
    refine ⟨fun u => (N + m) * 2 * log u + ((N + m) * A + κ) - κ * u, ?_, fun z1 σ hu hs => ?_⟩
    · have h1 : Tendsto (fun u : ℝ => u * ((N + m) * 2 * (log u / u) - κ)) atTop atBot := by
        have h2 : Tendsto (fun u : ℝ => (N + m) * 2 * (log u / u) - κ) atTop (𝓝 ((N + m) * 2 * 0 - κ)) := (isLittleO_log_id_atTop.tendsto_div_nhds_zero.const_mul _).sub_const _
        exact tendsto_id.atTop_mul_neg (by linarith) h2
      refine (tendsto_atBot_add_const_left _ ((N + m) * A + κ) h1).congr' ?_
      filter_upwards [eventually_gt_atTop 0] with u hu
      field_simp; ring
    · set u := z1 + exp σ * e with hudef
      have h0 := hσ u σ hu hs
      have hlu : 0 ≤ log u := log_nonneg hu
      have hz1 : z1 ≤ u := by have := mul_nonneg (exp_pos σ).le he; linarith
      have hg : ∀ x, x ≤ u * (1 + K * Δ) → log (L.g x) ≤ log (2 + K * Δ) + log u := fun x hx => by
        refine (soft hL x).1.trans ?_
        rw [← log_mul (by linarith) (by linarith)]
        refine log_le_log (by positivity) ?_
        have : max x 0 ≤ u * (1 + K * Δ) := max_le hx (by positivity)
        nlinarith
      have h1 : ∀ i ∈ F, n i * max (σ + log (L.g (z1 + exp σ * d i)) + j i) 0 ≤ n i * (A + 2 * log u) := fun i hi => by
        refine mul_le_mul_of_nonneg_left (max_le ?_ (by positivity)) (hn i hi).le
        have h3 := hg (z1 + exp σ * d i) (by
          have a1 := mul_le_mul_of_nonneg_left ((le_abs_self (d i)).trans (hΔi i hi)) (exp_pos σ).le
          have a2 := mul_le_mul_of_nonneg_right hs (show 0 ≤ Δ by linarith)
          nlinarith)
        linarith [le_abs_self (j i), hJi i hi]
      have h2 := Finset.sum_le_sum h1
      rw [← Finset.sum_mul] at h2
      have h3 : m * (σ + log (L.g z1)) ≤ m * (A + 2 * log u) := by
        refine mul_le_mul_of_nonneg_left ?_ hm
        have := hg z1 (by nlinarith)
        linarith
      have h4 := mul_le_mul_of_nonneg_left (soft hL u).2 hκ.le
      unfold tail
      rw [← hudef]
      linarith

end Law

/-! ## The theorem -/

/-- The baseline with `z = z1` at the point `y1`, and `s = e ^ σ`. -/
noncomputable def zBase (L : Law) (y1 : ℝ) (θ : ℝ × ℝ) : Base := L.base (y1 - θ.1 / exp θ.2) (exp θ.2)

lemma zBase_eq (L : Law) (y1 : ℝ) (θ : ℝ × ℝ) (x : ℝ) : (zBase L y1 θ).haz x = exp θ.2 * L.g (θ.1 + exp θ.2 * (L.y x - y1)) * L.J x ∧ (zBase L y1 θ).cum x = L.G (θ.1 + exp θ.2 * (L.y x - y1)) := by
  have e : exp θ.2 * (L.y x - (y1 - θ.1 / exp θ.2)) = θ.1 + exp θ.2 * (L.y x - y1) := by
    have := exp_ne_zero θ.2; field_simp; ring
  simp only [zBase, Law.base, e, and_self]

/-- **Theorem A3** of additive_distributional.rst, for the six laws with a place and a spread. Let one balance hold a failure, and let all ages of a second be after all those of the first. For a Weibull or a Gumbel let a unit of the second have been seen at or after
the last failure. Then there is a highest point. -/
theorem additive_best_exists (L : Law) {D : AddData ι p} (hD : D.Legal) (hi : D.Independent) {B1 B2 : Finset ι} {w1 w2 : ι → ℝ} (h1 : Balance D B1 w1) (h2 : Balance D B2 w2) (hne : B2.Nonempty)
    (hfail : ∃ f ∈ B1, f ∈ D.failed) (hlater : ∀ i ∈ B1, ∀ k ∈ B2, D.x i < D.x k) (hlast : IsExp L → ∃ k ∈ B2, ∀ i ∈ D.failed, D.x i ≤ D.x k) : ∃ m s β, IsAddBest D L m s β := by
  classical
  obtain ⟨f, hf, hfF⟩ := hfail
  obtain ⟨l, hl, hlmax⟩ := Finset.exists_max_image B2 D.x hne
  obtain ⟨o, ho, homax⟩ := Finset.exists_max_image B1 D.x ⟨f, hf⟩
  obtain ⟨C, κ, hκ, hceil⟩ := ceiling_in_baseline hD h1 h2 hf hfF hl
  set y1 := L.y (D.x o) with hy1
  set e := L.y (D.x l) - y1 with he
  have he0 : 0 < e := sub_pos.2 (L.y_lt (hD.x_pos o) (hlater o ho l hl))
  have hymono : ∀ {a b}, 0 < a → a ≤ b → L.y a ≤ L.y b := fun ha hab => by
    rcases hab.eq_or_lt with rfl | h
    exacts [le_rfl, (L.y_lt ha h).le]
  set d : ι → ℝ := fun i => L.y (D.x i) - y1 with hd
  set j : ι → ℝ := fun i => log (L.J (D.x i)) with hj
  have hlast' : IsExp L → ∀ i ∈ D.failed, d i ≤ e := fun hL i hiF => by
    obtain ⟨k, hk, hkm⟩ := hlast hL
    exact sub_le_sub_right (hymono (hD.x_pos i) ((hkm i hiF).trans (hlmax k hk))) _
  -- the sum over the first balance
  set W := ∑ i ∈ B1, w1 i * L.J (D.x i) with hW
  have hW0 : 0 < W := Finset.sum_pos (fun i hi => mul_pos (h1.pos i hi) (L.J_pos (hD.x_pos i))) ⟨f, hf⟩
  let E : ℝ × ℝ → ℝ := fun θ => C + D.n f * log W + (tail L D.failed D.n d j κ e θ.1 θ.2 + D.n f * (θ.2 + log (L.g θ.1)))
  have hcurve : ∀ i, Continuous fun θ : ℝ × ℝ => θ.1 + exp θ.2 * (L.y (D.x i) - y1) := fun i => by fun_prop
  have hE : ∀ θ β, D.Finite (zBase L y1 θ) β → D.logLik (zBase L y1 θ) β ≤ E θ := by
    intro θ β hfin
    have hpos : ∀ i, 0 < (zBase L y1 θ).haz (D.x i) := fun i => L.base_haz_pos _ (exp_pos _) (hD.x_pos i)
    refine (hceil _ β hpos (fun i => (L.base_cum_pos _ _ _).le) hfin).trans ?_
    have a1 : log (∑ i ∈ B1, w1 i * (zBase L y1 θ).haz (D.x i)) ≤ log W + (θ.2 + log (L.g θ.1)) := by
      have a2 : ∑ i ∈ B1, w1 i * (zBase L y1 θ).haz (D.x i) ≤ W * (exp θ.2 * L.g θ.1) := by
        rw [hW, Finset.sum_mul]
        refine Finset.sum_le_sum fun i hi => ?_
        rw [(zBase_eq L y1 θ _).1]
        have a3 : L.g (θ.1 + exp θ.2 * (L.y (D.x i) - y1)) ≤ L.g θ.1 := L.g_mono.monotone (by
          have := mul_nonpos_of_nonneg_of_nonpos (exp_pos θ.2).le (sub_nonpos.2 (hymono (hD.x_pos i) (homax i hi))); linarith)
        have a4 := mul_le_mul_of_nonneg_left a3 (mul_nonneg (mul_nonneg (h1.pos i hi).le (L.J_pos (hD.x_pos i)).le) (exp_pos θ.2).le)
        linarith
      have a5 := log_le_log (Finset.sum_pos (fun i hi => mul_pos (h1.pos i hi) (hpos i)) ⟨f, hf⟩) a2
      rwa [log_mul hW0.ne' (mul_pos (exp_pos _) (L.g_pos _)).ne', log_mul (exp_ne_zero _) (L.g_pos _).ne', log_exp] at a5
    have a6 : ∀ i, log ((zBase L y1 θ).haz (D.x i)) = θ.2 + log (L.g (θ.1 + exp θ.2 * d i)) + j i := fun i => by
      rw [(zBase_eq L y1 θ _).1, log_mul (mul_pos (exp_pos _) (L.g_pos _)).ne' (L.J_pos (hD.x_pos i)).ne', log_mul (exp_ne_zero _) (L.g_pos _).ne', log_exp]
    have a7 := mul_le_mul_of_nonneg_left a1 (hD.n_pos f).le
    simp only [lid, E, tail, a6, (zBase_eq L y1 θ _).2]
    linarith
  have hnF : ∀ i ∈ D.failed, 0 < D.n i := fun i _ => hD.n_pos i
  obtain ⟨c, hc0, hleft⟩ := tail_left (j := j) L hnF hκ hlast'
  have hfall : ∀ (U : Ultrafilter ℕ) (u : ℕ → ℝ × ℝ) (x y : EReal), (U : Filter ℕ) ≤ atTop → Tendsto (fun n => ((u n).1 : EReal)) U (𝓝 x) → Tendsto (fun n => ((u n).2 : EReal)) U (𝓝 y) →
      (x = ⊤ ∨ x = ⊥ ∨ y = ⊤ ∨ y = ⊥) → Tendsto (fun n => E (u n)) U atBot := by
    intro U u x y _ hx hy hoff
    refine tendsto_atBot_add_const_left _ _ ?_
    set r := e / 2 with hr
    have hr0 : 0 < r := half_pos he0
    by_cases hyt : y = ⊤
    · -- `s` goes to infinity
      rw [hyt] at hy
      have hσ : Tendsto (fun n => (u n).2) U atTop := EReal.tendsto_coe_nhds_top_iff.1 hy
      have hs : Tendsto (fun n => exp (u n).2) U atTop := tendsto_exp_atTop.comp hσ
      rcases U.em fun n => (u n).1 ≤ -(exp (u n).2 * r) with hA | hA
      · -- the place is far to the right
        have hlim : Tendsto (fun s : ℝ => c + c * (log s + log (1 + s)) + D.n f * (log s + 1 - s * r)) atTop atBot := by
          have h3 : Tendsto (fun s : ℝ => s * ((2 * c + D.n f) * (log (1 + s) / s) - D.n f * r)) atTop atBot := by
            have h5 : Tendsto (fun s : ℝ => log (1 + s) / s) atTop (𝓝 0) := by
              have h6 : Tendsto (fun s : ℝ => log (1 + s) / (1 + s) * ((1 + s) / s)) atTop (𝓝 (0 * 1)) := by
                refine (isLittleO_log_id_atTop.tendsto_div_nhds_zero.comp (tendsto_atTop_add_const_left _ 1 tendsto_id)).mul ?_
                have h7 : Tendsto (fun s : ℝ => 1 / s + 1) atTop (𝓝 (0 + 1)) := (tendsto_const_nhds.div_atTop tendsto_id).add_const 1
                rw [zero_add] at h7
                refine h7.congr' ?_
                filter_upwards [eventually_gt_atTop 0] with s hs; field_simp
              rw [zero_mul] at h6
              refine h6.congr' ?_
              filter_upwards [eventually_gt_atTop 0] with s hs
              have : 1 + s ≠ 0 := by linarith
              field_simp
            have h4 := (h5.const_mul (2 * c + D.n f)).sub_const (D.n f * r)
            rw [mul_zero, zero_sub] at h4
            exact tendsto_id.atTop_mul_neg (neg_neg_of_pos (mul_pos (hD.n_pos f) hr0)) h4
          refine tendsto_atBot_mono' _ ?_ (tendsto_atBot_add_const_left _ (c + D.n f) h3)
          filter_upwards [eventually_ge_atTop 1] with s hs
          have a1 : log s ≤ log (1 + s) := log_le_log (by linarith) (by linarith)
          have a2 := mul_le_mul_of_nonneg_left a1 hc0
          have a3 := mul_le_mul_of_nonneg_left a1 (hD.n_pos f).le
          have a4 : s * ((2 * c + D.n f) * (log (1 + s) / s) - D.n f * r) = (2 * c + D.n f) * log (1 + s) - D.n f * r * s := by field_simp
          rw [a4]; linarith
        refine tendsto_atBot_mono' _ ?_ (hlim.comp hs)
        filter_upwards [hA, hσ.eventually_ge_atTop 0] with n n1 n2
        have hsr : 0 ≤ exp (u n).2 * r := by positivity
        have a1 := hleft (u n).1 (u n).2 (by linarith)
        have a2 := L.log_g_le (z := (u n).1) (by linarith)
        rw [abs_of_nonneg n2] at a1
        have a3 := mul_le_mul_of_nonneg_left (show (u n).2 + log (L.g (u n).1) ≤ (u n).2 + 1 - exp (u n).2 * r by linarith) (hD.n_pos f).le
        simp only [Function.comp, log_exp]
        linarith
      · -- it is not: the last age is far on
        obtain ⟨Ψ, hΨ, hb⟩ := tail_right (j := j) (d := d) L hnF hκ hlast' he0.le (1 / r) (by positivity) (hD.n_pos f).le
        have hz : Tendsto (fun n => (u n).1 + exp (u n).2 * e) U atTop := by
          refine tendsto_atTop_mono' _ ?_ (hs.atTop_mul_const hr0)
          filter_upwards [hA] with n n1
          rw [not_le] at n1
          have : e = r + r := by rw [hr]; ring
          rw [this]; nlinarith
        refine tendsto_atBot_mono' _ ?_ (hΨ.comp hz)
        filter_upwards [hA, hz.eventually_ge_atTop 1] with n n1 n2
        rw [not_le] at n1
        refine hb _ _ n2 ?_
        rw [one_div, ← div_eq_inv_mul, le_div_iff₀ hr0]
        have : e = r + r := by rw [hr]; ring
        rw [this]; nlinarith
    · -- `s` stays bounded
      obtain ⟨S, hS⟩ : ∃ S : ℝ, ∀ᶠ n in (U : Filter ℕ), (u n).2 ≤ S := by
        obtain ⟨S, hS, -⟩ := EReal.lt_iff_exists_real_btwn.1 (lt_top_iff_ne_top.2 hyt)
        exact ⟨S, (hy.eventually_lt_const hS).mono fun n hn => (EReal.coe_lt_coe_iff.1 hn).le⟩
      by_cases hxt : x = ⊤
      · rw [hxt] at hx
        have hz1 : Tendsto (fun n => (u n).1) U atTop := EReal.tendsto_coe_nhds_top_iff.1 hx
        obtain ⟨Ψ, hΨ, hb⟩ := tail_right (j := j) (d := d) L hnF hκ hlast' he0.le (exp S) (exp_pos _) (hD.n_pos f).le
        have hz : Tendsto (fun n => (u n).1 + exp (u n).2 * e) U atTop := tendsto_atTop_mono (fun n => by have := mul_pos (exp_pos (u n).2) he0; linarith) hz1
        refine tendsto_atBot_mono' _ ?_ (hΨ.comp hz)
        filter_upwards [hS, hz.eventually_ge_atTop 1] with n n1 n2
        refine hb _ _ n2 ((exp_le_exp.2 n1).trans ?_)
        exact le_mul_of_one_le_right (exp_pos S).le n2
      · -- nothing grows, and what the first failure adds falls
        obtain ⟨Z, hZ⟩ : ∃ Z : ℝ, ∀ᶠ n in (U : Filter ℕ), (u n).1 ≤ Z := by
          obtain ⟨Z, hZ, -⟩ := EReal.lt_iff_exists_real_btwn.1 (lt_top_iff_ne_top.2 hxt)
          exact ⟨Z, (hx.eventually_lt_const hZ).mono fun n hn => (EReal.coe_lt_coe_iff.1 hn).le⟩
        have hbd : ∃ T : ℝ, ∀ᶠ n in (U : Filter ℕ), tail L D.failed D.n d j κ e (u n).1 (u n).2 ≤ T := by
          refine ⟨∑ i ∈ D.failed, D.n i * max (S + log (L.g (Z + exp S * |d i|)) + j i) 0, ?_⟩
          filter_upwards [hS, hZ] with n n1 n2
          refine (sub_le_self _ (mul_pos hκ (L.G_pos _)).le).trans (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (max_le_max ?_ le_rfl) (hD.n_pos i).le)
          have a1 : (u n).1 + exp (u n).2 * d i ≤ Z + exp S * |d i| := by
            have a2 := mul_le_mul_of_nonneg_left (le_abs_self (d i)) (exp_pos (u n).2).le
            have a3 := mul_le_mul_of_nonneg_right (exp_le_exp.2 n1) (abs_nonneg (d i))
            linarith
          have a4 := log_le_log (L.g_pos _) (L.g_mono.monotone a1)
          linarith
        obtain ⟨T, hT⟩ := hbd
        have hdown : Tendsto (fun n => (u n).2 + log (L.g (u n).1)) U atBot := by
          by_cases hyb : y = ⊥
          · rw [hyb] at hy
            have hσ : Tendsto (fun n => (u n).2) U atBot := EReal.tendsto_coe_nhds_bot_iff.1 hy
            refine tendsto_atBot_mono' _ ?_ (tendsto_atBot_add_const_right _ (log (L.g Z)) hσ)
            filter_upwards [hZ] with n n1
            exact add_le_add le_rfl (log_le_log (L.g_pos _) (L.g_mono.monotone n1))
          · have hxb : x = ⊥ := by tauto
            rw [hxb] at hx
            have hz1 : Tendsto (fun n => (u n).1) U atBot := EReal.tendsto_coe_nhds_bot_iff.1 hx
            refine tendsto_atBot_mono' _ ?_ (tendsto_atBot_add_const_left _ (S + 1) hz1)
            filter_upwards [hS, hz1.eventually_le_atBot 0] with n n1 n2
            linarith [L.log_g_le n2]
        refine tendsto_atBot_mono' _ ?_ (tendsto_atBot_add_const_left _ T (hdown.const_mul_atBot (hD.n_pos f)))
        filter_upwards [hT] with n n1 using add_le_add n1 le_rfl
  obtain ⟨θ, β, hfin, hmax⟩ := best_of_falls hD hi (F := zBase L y1)
    (fun i => by
      have : (fun θ => (zBase L y1 θ).haz (D.x i)) = fun θ => exp θ.2 * L.g (θ.1 + exp θ.2 * (L.y (D.x i) - y1)) * L.J (D.x i) := funext fun θ => (zBase_eq L y1 θ _).1
      rw [this]; exact ((continuous_exp.comp continuous_snd).mul (L.continuous_g.comp (hcurve i))).mul continuous_const)
    (fun i => by
      have : (fun θ => (zBase L y1 θ).cum (D.x i)) = fun θ => L.G (θ.1 + exp θ.2 * (L.y (D.x i) - y1)) := funext fun θ => (zBase_eq L y1 θ _).2
      rw [this]; exact L.continuous_G.comp (hcurve i))
    (fun θ i => L.base_haz_pos _ (exp_pos _) (hD.x_pos i)) (fun θ i => (L.base_cum_pos _ _ _).le) hE hfall
  refine ⟨_, _, β, exp_pos θ.2, hfin, fun m' s' β' hs' hf' => ?_⟩
  have e1 : L.base m' s' = zBase L y1 (s' * (y1 - m'), log s') := by
    simp only [zBase, exp_log hs']
    congr 1; field_simp; ring
  rw [e1] at hf' ⊢
  exact hmax _ β' hf'

end Surpyval.AdditiveBestExists

#print axioms Surpyval.AdditiveBestExists.additive_best_exists
