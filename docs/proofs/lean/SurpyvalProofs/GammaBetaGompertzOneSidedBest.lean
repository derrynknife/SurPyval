import SurpyvalProofs.GammaBetaGompertzOneSided

/-!
# When there is a best answer on one-sided rows: any family

What Theorems 2 (ii) and 3 (ii) of `docs/proofs/gamma_beta_gompertz.rst` share. The family has a way out along which it spreads out flat, and the chance to fail by each age tends to the same number.

* `nearly_flat`: if the chances to fail by the ages of the rows differ by `η` at most, the log-likelihood is at most `E` and a number times `η`.
* `Flattens`: members whose chances come to `p̂`, with the differences like `ε ℓ(x)`. `flat_reached`: their log-likelihood comes as near to `E` as wanted. `flat_beaten`: what the `ℓ` say of whether some is above.
* `best_iff_level`: there is a best member exactly when some member is at least level with `E`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzOneSided

variable {Q : List Mark} {F : ℝ → ℝ}

/-- If the chances to fail by the ages of the rows are within `η` of each other, the log-likelihood is little above `E` at most. -/
theorem nearly_flat (h : Fair Q) (c : Crossed Q) (h0 : ∀ q ∈ Q, 0 < F q.1 ∧ F q.1 < 1) {η : ℝ} (hη : 0 ≤ η) (near : ∀ q ∈ Q, ∀ r ∈ Q, F q.1 - F r.1 ≤ η) : markLik Q F ≤ flatLik Q + (fails Q + runs Q) * η := by
  obtain ⟨a, b, -, -⟩ := share_in h c
  have ne : (Q.map fun q => F q.1).toFinset.Nonempty := by
    obtain ⟨q, hq, -⟩ := c
    exact ⟨F q.1, by simp only [List.mem_toFinset, List.mem_map]; exact ⟨q, hq, rfl⟩⟩
  set p := (Q.map fun q => F q.1).toFinset.max' ne
  have hp := (Q.map fun q => F q.1).toFinset.max'_mem ne
  simp only [List.mem_toFinset, List.mem_map] at hp
  obtain ⟨r, hr, er⟩ := hp
  have er : F r.1 = p := er
  have top : ∀ q ∈ Q, F q.1 ≤ p := fun q hq => (Q.map fun q => F q.1).toFinset.le_max' _ (by simp only [List.mem_toFinset, List.mem_map]; exact ⟨q, hq, rfl⟩)
  have p0 : 0 < p := er ▸ (h0 r hr).1
  have p1 : p < 1 := er ▸ (h0 r hr).2
  have one : markLik Q F ≤ fails Q * log p + runs Q * log (1 - p + η) := by
    unfold markLik fails runs
    rw [← List.sum_map_mul_right, ← List.sum_map_mul_right, ← List.sum_map_add]
    refine List.sum_le_sum fun q hq => add_le_add (mul_le_mul_of_nonneg_left (log_le_log (h0 q hq).1 (top q hq)) (h q hq).1) (mul_le_mul_of_nonneg_left (log_le_log (by linarith [(h0 q hq).2]) ?_) (h q hq).2)
    have := near r hr q hq
    rw [er] at this; linarith
  have e1 : 0 < 1 + η := by linarith
  have s0 : 0 < p / (1 + η) := by positivity
  have s1 : p / (1 + η) < 1 := by rw [div_lt_one e1]; linarith
  have k := const_le h c s0 s1
  have e2 : 1 - p / (1 + η) = (1 - p + η) / (1 + η) := by field_simp; ring
  rw [e2, log_div p0.ne' e1.ne', log_div (by linarith) e1.ne'] at k
  have l : log (1 + η) ≤ η := by linarith [log_le_sub_one_of_pos e1]
  nlinarith

/-- Members of a family, `F m` their chances to fail by an age, that spread out flat: the chances to fail by the ages of the rows come to `p̂`, and their differences from it are like `ε ℓ(x)`. -/
def Flattens {M : Type*} (U : Set M) (F : M → ℝ → ℝ) (Q : List Mark) (ℓ : ℝ → ℝ) : Prop :=
  ∀ η : ℝ, 0 < η → ∃ m ∈ U, ∃ ε : ℝ, 0 < ε ∧ ε < η ∧ ∀ q ∈ Q, |(F m q.1 - share Q) / ε - ℓ q.1| ≤ η

variable {M : Type*} {U : Set M} {G : M → ℝ → ℝ} {ℓ : ℝ → ℝ}

/-- A sequence of them. -/
lemma Flattens.sequence (f : Flattens U G Q ℓ) : ∃ (m : ℕ → M) (ε : ℕ → ℝ), (∀ n, m n ∈ U) ∧ (∀ n, 0 < ε n) ∧ Tendsto ε atTop (𝓝 0) ∧ ∀ q ∈ Q, Tendsto (fun n => (G (m n) q.1 - share Q) / ε n) atTop (𝓝 (ℓ q.1)) := by
  choose m hm ε h0 h1 h2 using fun n : ℕ => f (1 / ((n : ℝ) + 1)) (by positivity)
  have z : Tendsto (fun n : ℕ => 1 / ((n : ℝ) + 1)) atTop (𝓝 0) := tendsto_one_div_add_atTop_nhds_zero_nat
  refine ⟨m, ε, hm, h0, squeeze_zero (fun n => (h0 n).le) (fun n => (h1 n).le) z, fun q hq => ?_⟩
  rw [tendsto_iff_dist_tendsto_zero]
  exact squeeze_zero (fun n => dist_nonneg) (fun n => by rw [Real.dist_eq]; exact h2 n q hq) z

/-- How fast `log` moves along such a sequence. -/
lemma log_moves {u ε : ℕ → ℝ} {p a : ℝ} (hp : 0 < p) (h0 : ∀ n, 0 < ε n) (z : Tendsto ε atTop (𝓝 0)) (t : Tendsto (fun n => (u n - p) / ε n) atTop (𝓝 a)) : Tendsto (fun n => (log (u n) - log p) / ε n) atTop (𝓝 (a / p)) := by
  have k := t.mul z
  rw [mul_zero] at k
  have near : Tendsto u atTop (𝓝 p) := by
    have := (k.congr fun n => div_mul_cancel₀ _ (h0 n).ne').add_const p
    simpa using this
  have c : Tendsto (dslope log p) (𝓝 p) (𝓝 p⁻¹) := by
    have := continuousAt_dslope_same.2 (hasDerivAt_log hp.ne').differentiableAt
    rwa [ContinuousAt, dslope_same, Real.deriv_log] at this
  refine (t.mul (c.comp near)).congr fun n => ?_
  have := sub_smul_dslope log p (u n)
  simp only [smul_eq_mul] at this
  simp only [Function.comp]; rw [← this]; ring

/-- What the log-likelihood gains on `E`, over `ε`. -/
lemma flat_gain (h : Fair Q) (c : Crossed Q) {m : ℕ → M} {ε : ℕ → ℝ} (h0 : ∀ n, 0 < ε n) (z : Tendsto ε atTop (𝓝 0)) (t : ∀ q ∈ Q, Tendsto (fun n => (G (m n) q.1 - share Q) / ε n) atTop (𝓝 (ℓ q.1))) :
    Tendsto (fun n => (markLik Q (G (m n)) - flatLik Q) / ε n) atTop (𝓝 ((Q.map fun q => q.2.1 * ℓ q.1).sum / share Q - (Q.map fun q => q.2.2 * ℓ q.1).sum / (1 - share Q))) := by
  obtain ⟨-, -, p0, p1⟩ := share_in h c
  set p := share Q
  have e : ∀ n, (markLik Q (G (m n)) - flatLik Q) / ε n = (Q.map fun q => q.2.1 * ((log (G (m n) q.1) - log p) / ε n) + q.2.2 * ((log (1 - G (m n) q.1) - log (1 - p)) / ε n)).sum := fun n => by
    have : flatLik Q = (Q.map fun q => q.2.1 * log p + q.2.2 * log (1 - p)).sum := (markLik_const (Q := Q) p).symm
    rw [this]; unfold markLik
    rw [← sum_map_sub, div_eq_mul_inv, ← List.sum_map_mul_right]
    exact congrArg List.sum (List.map_congr_left fun q _ => by ring)
  have g : (Q.map fun q => q.2.1 * ℓ q.1).sum / p - (Q.map fun q => q.2.2 * ℓ q.1).sum / (1 - p) = (Q.map fun q => q.2.1 * (ℓ q.1 / p) + q.2.2 * (-ℓ q.1 / (1 - p))).sum := by
    rw [div_eq_mul_inv, div_eq_mul_inv, ← List.sum_map_mul_right, ← List.sum_map_mul_right, ← sum_map_sub]
    exact congrArg List.sum (List.map_congr_left fun q _ => by ring)
  simp only [e, g]
  clear e g h c
  clear_value p
  induction Q with
  | nil => simp
  | cons q R ih =>
    simp only [List.map_cons, List.sum_cons]
    have t1 := t q (by simp)
    have l1 := log_moves p0 h0 z t1
    have l2 := log_moves (u := fun n => 1 - G (m n) q.1) (a := -ℓ q.1) (by linarith : 0 < 1 - p) h0 z (t1.neg.congr fun n => by ring)
    exact ((l1.const_mul _).add (l2.const_mul _)).add (ih fun r hr => t r (by simp [hr]))

/-- Such members come as near to `E` as wanted. -/
theorem flat_reached (h : Fair Q) (c : Crossed Q) (f : Flattens U G Q ℓ) {e : ℝ} (he : e < flatLik Q) : ∃ m ∈ U, e < markLik Q (G m) := by
  obtain ⟨m, ε, hm, h0, z, t⟩ := f.sequence
  have k := (flat_gain h c h0 z t).mul z
  rw [mul_zero] at k
  have k' : Tendsto (fun n => markLik Q (G (m n)) - flatLik Q) atTop (𝓝 0) := k.congr fun n => div_mul_cancel₀ _ (h0 n).ne'
  obtain ⟨n, hn⟩ := (k'.eventually (lt_mem_nhds (by linarith : e - flatLik Q < 0))).exists
  exact ⟨m n, hm n, by linarith⟩

/-- If what they gain is above 0, some member is above `E`. -/
theorem flat_beaten (h : Fair Q) (c : Crossed Q) (f : Flattens U G Q ℓ) (gain : (Q.map fun q => q.2.2 * ℓ q.1).sum / (1 - share Q) < (Q.map fun q => q.2.1 * ℓ q.1).sum / share Q) : ∃ m ∈ U, flatLik Q < markLik Q (G m) := by
  obtain ⟨m, ε, hm, h0, z, t⟩ := f.sequence
  obtain ⟨n, hn⟩ := ((flat_gain h c h0 z t).eventually (lt_mem_nhds (by linarith : 0 < (Q.map fun q => q.2.1 * ℓ q.1).sum / share Q - (Q.map fun q => q.2.2 * ℓ q.1).sum / (1 - share Q)))).exists
  exact ⟨m n, hm n, by have := (div_pos_iff_of_pos_right (h0 n)).1 hn; linarith⟩

/-- For `ℓ(x) = y(x) - y₁` the gain is above 0 exactly if the units found failed have the higher mean `y`. -/
lemma gain_iff (h : Fair Q) (c : Crossed Q) (y : ℝ → ℝ) (y₁ : ℝ) : (Q.map fun q => q.2.2 * (y q.1 - y₁)).sum / (1 - share Q) < (Q.map fun q => q.2.1 * (y q.1 - y₁)).sum / share Q ↔ runMean Q y < failMean Q y := by
  obtain ⟨a, b, p0, p1⟩ := share_in h c
  have e1 : (Q.map fun q => q.2.1 * (y q.1 - y₁)).sum = fails Q * (failMean Q y - y₁) := by
    have : ∀ q : Mark, q.2.1 * (y q.1 - y₁) = q.2.1 * y q.1 - q.2.1 * y₁ := fun q => by ring
    simp only [this]; rw [sum_map_sub, List.sum_map_mul_right]; unfold failMean; field_simp; unfold fails; ring
  have e2 : (Q.map fun q => q.2.2 * (y q.1 - y₁)).sum = runs Q * (runMean Q y - y₁) := by
    have : ∀ q : Mark, q.2.2 * (y q.1 - y₁) = q.2.2 * y q.1 - q.2.2 * y₁ := fun q => by ring
    simp only [this]; rw [sum_map_sub, List.sum_map_mul_right]; unfold runMean; field_simp; unfold runs; ring
  have e3 : 1 - share Q = runs Q / (fails Q + runs Q) := by unfold share; field_simp; ring
  rw [e1, e2, e3]
  unfold share
  have s : 0 < fails Q + runs Q := by linarith
  rw [show runs Q * (runMean Q y - y₁) / (runs Q / (fails Q + runs Q)) = (fails Q + runs Q) * (runMean Q y - y₁) by field_simp,
    show fails Q * (failMean Q y - y₁) / (fails Q / (fails Q + runs Q)) = (fails Q + runs Q) * (failMean Q y - y₁) by field_simp, mul_lt_mul_iff_right₀ s]
  constructor <;> intro <;> linarith

variable [TopologicalSpace M]

/-- A family that spreads out flat, and whose log-likelihood is little above `E` at most outside a closed and bounded set of parameters: there is a best member exactly when some member is at least level with `E`. -/
theorem best_iff_level (h : Fair Q) (c : Crossed Q) (f : Flattens U G Q ℓ) (cont : ContinuousOn (fun m => markLik Q (G m)) U) (ways : ∀ e, flatLik Q < e → ∃ K ⊆ U, IsCompact K ∧ ∀ m ∈ U, m ∉ K → markLik Q (G m) < e) :
    (∃ m ∈ U, ∀ m' ∈ U, markLik Q (G m') ≤ markLik Q (G m)) ↔ ∃ m ∈ U, flatLik Q ≤ markLik Q (G m) := by
  constructor
  · rintro ⟨m, hm, best⟩
    refine ⟨m, hm, ?_⟩
    by_contra hn
    obtain ⟨m', hm', k⟩ := flat_reached h c f (not_le.1 hn)
    exact absurd (best m' hm') (not_le.2 k)
  · rintro ⟨m, hm, k⟩
    by_cases q : ∃ m ∈ U, flatLik Q < markLik Q (G m)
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

end Surpyval.GammaBetaGompertzOneSided

#print axioms Surpyval.GammaBetaGompertzOneSided.nearly_flat
#print axioms Surpyval.GammaBetaGompertzOneSided.flat_reached
#print axioms Surpyval.GammaBetaGompertzOneSided.flat_beaten
#print axioms Surpyval.GammaBetaGompertzOneSided.best_iff_level
