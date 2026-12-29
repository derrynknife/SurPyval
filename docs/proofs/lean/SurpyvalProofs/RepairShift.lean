import SurpyvalProofs.RepairKijimaBest

/-!
# Imperfect repair: the best answer of Kijima I and II from the data alone (`docs/proofs/repair.rst`, the Corollary to Theorem 4)

`shift` is `Δ` of the page, the slope with which the likelihood leaves the edge.
-/

open Finset Real Filter Topology

namespace Surpyval.RepairShift

open RepairAges RepairRows Rows RepairBest RepairAra RepairNone RepairKijima RepairKijimaBest

variable {ι : Type*} [Fintype ι] {p : ℕ} {S : Rows ι p}

/-- `l_r` of the page. -/
noncomputable def ell (S : Rows ι p) (r : ι) : ℝ := if S.d r = 0 then log (S.x r) else log (S.a r)

/-- `l'_r` of the page. -/
noncomputable def ell' (S : Rows ι p) (r : ι) : ℝ := if S.d r = 0 then log (S.x r) - 1 else log (S.a r)

/-- `Δ` of the page. -/
noncomputable def shift (S : Rows ι p) (θ : ℝ × (Fin p → ℝ)) (c : ℝ) : ℝ :=
  (∑ r, if S.fail r then ell S r else 0) - ∑ r, S.x r * exp (eta S θ r + c * S.d r) * ell' S r

/-- An age over its highest power of `q` tends to the coefficient. -/
lemma age_over_power {v : ℝ → ℝ} {d : ℕ} {a : ℝ} (h : AgeAt v d a) (hd : 0 < d) : Tendsto (fun q => v q / q ^ d) atTop (𝓝 a) := by
  obtain ⟨⟨c, -, rfl, e⟩, -⟩ := h
  have h1 : ∀ j ∈ Icc 1 d, Tendsto (fun q : ℝ => c j * q ^ j / q ^ d) atTop (𝓝 (if j = d then c d else 0)) := fun j hj => by
    split_ifs with hjd
    · subst hjd
      refine tendsto_const_nhds.congr' ?_
      filter_upwards [eventually_gt_atTop 0] with q hq
      field_simp
    · have hlt : j < d := lt_of_le_of_ne (mem_Icc.1 hj).2 hjd
      have h2 : Tendsto (fun q : ℝ => c j / q ^ (d - j)) atTop (𝓝 0) :=
        tendsto_const_nhds.div_atTop (tendsto_pow_atTop (by omega))
      refine h2.congr' ?_
      filter_upwards [eventually_gt_atTop 0] with q hq
      rw [show q ^ d = q ^ (d - j) * q ^ j by rw [← pow_add]; congr 1; omega]
      field_simp
  have h3 := tendsto_finsetSum _ h1
  rw [sum_ite_eq' (Icc 1 d) d, ite_eq_left (mem_Icc.2 ⟨hd, le_rfl⟩)] at h3
  refine h3.congr fun q => ?_
  rw [e, sum_div]

lemma log_over_power {f : ℝ → ℝ} {d : ℕ} {a : ℝ} (ha : 0 < a) (h : Tendsto (fun q => f q / q ^ d) atTop (𝓝 a)) :
    Tendsto (fun q => log (f q) - d * log q) atTop (𝓝 (log a)) := by
  refine (h.log ha.ne').congr' ?_
  filter_upwards [eventually_gt_atTop 0, h.eventually_const_lt ha] with q hq hf
  have hne : f q ≠ 0 := fun e => by rw [e, zero_div] at hf; exact lt_irrefl _ hf
  rw [log_div hne (by positivity), log_pow]

/-- `(e ^ (ε y) - 1) / ε` tends to the limit of `y`. -/
lemma exp_slope {ε y : ℝ → ℝ} {l : ℝ} (hε : Tendsto ε atTop (𝓝 0)) (hne : ∀ᶠ q in atTop, ε q ≠ 0) (hy : Tendsto y atTop (𝓝 l)) :
    Tendsto (fun q => (exp (ε q * y q) - 1) / ε q) atTop (𝓝 l) := by
  have h0 : Tendsto (fun q => |ε q| * (y q) ^ 2) atTop (𝓝 0) := by simpa using hε.abs.mul (hy.pow 2)
  have h1 : Tendsto (fun q => ε q * y q) atTop (𝓝 0) := by simpa using hε.mul hy
  have h2 : ∀ᶠ q in atTop, |ε q * y q| ≤ 1 := by
    have := h1.abs; rw [abs_zero] at this
    exact (this.eventually_lt_const one_pos).mono fun q hq => hq.le
  have h3 : Tendsto (fun q => (exp (ε q * y q) - 1) / ε q - y q) atTop (𝓝 0) := by
    refine squeeze_zero_norm' ?_ h0
    filter_upwards [h2, hne] with q h4 h5
    have h6 := abs_exp_sub_one_sub_id_le h4
    have e : (exp (ε q * y q) - 1) / ε q - y q = (exp (ε q * y q) - 1 - ε q * y q) / ε q := by field_simp
    rw [e, norm_div, Real.norm_eq_abs, Real.norm_eq_abs, div_le_iff₀ (abs_pos.2 h5)]
    refine h6.trans (le_of_eq ?_)
    rw [mul_pow, ← sq_abs (ε q)]; ring
  simpa using h3.add hy

/-- **Corollary** to Theorem 4 of repair.rst: along `b = 1 + c / log q` the likelihood leaves the edge with the slope `Δ`. -/
theorem slope_from_edge (h : S.Legal) (ht : ¬S.Tied) (θ : ℝ × (Fin p → ℝ)) {c : ℝ} (hc : c ≠ 0) :
    Tendsto (fun q => (S.logLik q (1 + c / log q) θ - edge S θ c) / (c / log q)) atTop (𝓝 (shift S θ c)) := by
  have hx := h.x_pos ht
  have hε : Tendsto (fun q => c / log q) atTop (𝓝 0) := tendsto_const_nhds.div_atTop tendsto_log_atTop
  have hl : ∀ᶠ q : ℝ in atTop, 0 < log q := tendsto_log_atTop.eventually_gt_atTop 0
  have hne : ∀ᶠ q : ℝ in atTop, c / log q ≠ 0 := by filter_upwards [hl] with q hq; positivity
  -- the logs of the ages at the two ends
  have logu : ∀ r, Tendsto (fun q => log (S.u r q) - S.d r * log q) atTop (𝓝 (ell S r)) := fun r => by
    by_cases hd : S.d r = 0
    · rw [ell, ite_eq_left hd]
      refine tendsto_const_nhds.congr fun q => ?_
      rw [Rows.u, (h.start r hd).2, hd]; simp
    · rw [ell, ite_eq_right hd]
      have hd' := Nat.pos_of_ne_zero hd
      have hV := (h.later r hd').1
      refine log_over_power hV.lead ?_
      have h1 : Tendsto (fun q : ℝ => S.x r / q ^ S.d r) atTop (𝓝 0) := tendsto_const_nhds.div_atTop (tendsto_pow_atTop hd)
      have := (age_over_power hV hd').add h1
      rw [add_zero] at this
      exact this.congr fun q => by rw [Rows.u, add_div]
  have row_J : ∀ r, Tendsto (fun q => (S.J r q (1 + c / log q) - S.x r * exp (c * S.d r)) / (c / log q)) atTop
      (𝓝 (S.x r * exp (c * S.d r) * ell' S r)) := fun r => by
    by_cases hd : S.d r = 0
    · rw [ell', ite_eq_left hd, hd]
      -- a first row: `x ^ b / b`
      have h1 : HasDerivAt (fun ε : ℝ => S.x r ^ (1 + ε) / (1 + ε)) (S.x r * (log (S.x r) - 1)) 0 := by
        have h2 : HasDerivAt (fun ε : ℝ => 1 + ε) 1 0 := (hasDerivAt_id (0 : ℝ)).const_add 1
        have h3 := (h2.const_rpow (hx r)).div h2 (by norm_num)
        refine h3.congr_deriv ?_
        simp; ring
      have h2 := (hasDerivAt_iff_tendsto_slope_zero.1 h1).comp (tendsto_nhdsWithin_iff.2 ⟨hε, hne⟩)
      have hb : ∀ᶠ q : ℝ in atTop, 0 < 1 + c / log q := by
        have := hε.const_add (1 : ℝ); rw [add_zero] at this
        exact this.eventually_const_lt one_pos
      have h3 : S.x r * exp (c * ((0 : ℕ) : ℝ)) * (log (S.x r) - 1) = S.x r * (log (S.x r) - 1) := by simp
      rw [h3]
      refine h2.congr' ?_
      filter_upwards [hb] with q hq
      simp only [Function.comp_apply, zero_add, add_zero, rpow_one, div_one, smul_eq_mul]
      rw [Rows.J, Rows.u, (h.start r hd).2, zero_add, zero_rpow hq.ne', Nat.cast_zero, mul_zero, exp_zero, mul_one, sub_zero, inv_mul_eq_div]
    · rw [ell', ite_eq_right hd]
      have hd' := Nat.pos_of_ne_zero hd
      have hV := (h.later r hd').1
      have hb : ∀ᶠ q : ℝ in atTop, 0 < 1 + c / log q := by
        have := hε.const_add (1 : ℝ); rw [add_zero] at this
        exact this.eventually_const_lt one_pos
      -- a point in the gap at which `t ^ (b - 1)` is its mean
      have pt : ∀ q, ∃ t, 0 < q → 0 < 1 + c / log q →
          S.v r q < t ∧ t < S.u r q ∧ S.J r q (1 + c / log q) = S.x r * exp ((1 + c / log q - 1) * log t) := fun q => by
        by_cases hh : 0 < q ∧ 0 < 1 + c / log q
        · obtain ⟨t, h1⟩ := exists_J_eq h (hx r) (hV.pos hd' hh.1) hh.2
          exact ⟨t, fun _ _ => h1⟩
        · exact ⟨0, fun h1 h2 => absurd ⟨h1, h2⟩ hh⟩
      choose t ht' using pt
      have logt : Tendsto (fun q => log (t q) - S.d r * log q) atTop (𝓝 (log (S.a r))) := by
        have lo := log_over_power hV.lead (age_over_power hV hd')
        have hi := logu r
        rw [ell, ite_eq_right hd] at hi
        refine tendsto_of_tendsto_of_tendsto_of_le_of_le' lo hi ?_ ?_ <;> filter_upwards [eventually_gt_atTop 0, hb] with q hq hq1
        · obtain ⟨h1, -, -⟩ := ht' q hq hq1
          exact sub_le_sub_right (log_le_log (hV.pos hd' hq) h1.le) _
        · obtain ⟨h1, h2, -⟩ := ht' q hq hq1
          exact sub_le_sub_right (log_le_log ((hV.pos hd' hq).trans h1) h2.le) _
      refine ((exp_slope hε hne logt).const_mul (S.x r * exp (c * S.d r))).congr' ?_
      filter_upwards [eventually_gt_atTop 0, hb, hl] with q hq hq1 hq2
      obtain ⟨-, -, h3⟩ := ht' q hq hq1
      rw [h3, show (1 + c / log q - 1) * log (t q) = c * S.d r + c / log q * (log (t q) - S.d r * log q) by field_simp; ring, exp_add]
      ring
  have whole : Tendsto (fun q => (∑ r, if S.fail r then log (S.u r q) - S.d r * log q else 0) -
      ∑ r, exp (eta S θ r) * ((S.J r q (1 + c / log q) - S.x r * exp (c * S.d r)) / (c / log q))) atTop
      (𝓝 ((∑ r, if S.fail r then ell S r else 0) - ∑ r, exp (eta S θ r) * (S.x r * exp (c * S.d r) * ell' S r))) := by
    refine (tendsto_finsetSum _ fun r _ => ?_).sub (tendsto_finsetSum _ fun r _ => (row_J r).const_mul _)
    split_ifs
    · exact logu r
    · exact tendsto_const_nhds
  have e : shift S θ c = (∑ r, if S.fail r then ell S r else 0) - ∑ r, exp (eta S θ r) * (S.x r * exp (c * S.d r) * ell' S r) := by
    rw [shift]; congr 1; exact sum_congr rfl fun r _ => by rw [exp_add]; ring
  rw [e]
  refine whole.congr' ?_
  filter_upwards [hl, hne] with q hq hq1
  rw [eq_div_iff hq1, sub_mul, sum_mul, sum_mul, Rows.logLik, edge]
  have e1 : ∀ r, (if S.fail r then log (S.u r q) - S.d r * log q else 0) * (c / log q) =
      (if S.fail r then eta S θ r + (1 + c / log q - 1) * log (S.u r q) else 0) - if S.fail r then eta S θ r + c * S.d r else 0 := fun r => by
    split_ifs
    · field_simp; ring
    · ring
  have e2 : ∀ r, exp (eta S θ r) * ((S.J r q (1 + c / log q) - S.x r * exp (c * S.d r)) / (c / log q)) * (c / log q) =
      exp (eta S θ r) * S.J r q (1 + c / log q) - S.x r * exp (eta S θ r + c * S.d r) := fun r => by
    rw [mul_assoc, div_mul_cancel₀ _ hq1, exp_add]; ring
  simp only [e1, e2, sum_sub_distrib]
  ring

/-- **Corollary** to Theorem 4 of repair.rst, of rows: given 1 to 3 of the theorem and the highest point of `F`, there is a best answer if `c = 0` or
`c Δ > 0`. -/
theorem best_of_shift (h : S.Legal) (ht : ¬S.Tied) (h2 : Twice S) (hs : ¬S.Separates) (h1 : ∀ q, 0 ≤ q → ¬S.OneAge q)
    {θ : ℝ × (Fin p → ℝ)} {c : ℝ} (hB : ∀ θ' c', edge S θ' c' ≤ edge S θ c) (hc : c = 0 ∨ 0 < c * shift S θ c) :
    S.HasBest (Set.Ici 0) (Set.Ioi 0) := by
  have K0 : ∀ q ∈ Set.Ici (0 : ℝ), 0 ≤ q := fun q hq => hq
  refine (kijima_best_iff h h2).2 ⟨ht, hs, h1, ?_⟩
  rcases hc with rfl | hc
  · refine ⟨(1, 1, θ), (dom_of_untied h ht K0).2 ⟨show (0 : ℝ) ≤ 1 from zero_le_one, show (0 : ℝ) < 1 from one_pos⟩, fun θ' c' => ?_⟩
    refine (hB θ' c').trans (le_of_eq ?_)
    show edge S θ 0 = S.logLik 1 1 θ
    rw [logLik_exponential, edge]
    simp only [zero_mul, add_zero, mul_comm (S.x _)]
  · have hc0 : c ≠ 0 := fun e => by rw [e, zero_mul] at hc; exact lt_irrefl _ hc
    have lim := (slope_from_edge h ht θ hc0).const_mul c
    have hb : ∀ᶠ q : ℝ in atTop, 0 < 1 + c / log q := by
      have : Tendsto (fun q => 1 + c / log q) atTop (𝓝 1) := by
        simpa using (tendsto_const_nhds.div_atTop tendsto_log_atTop).const_add (1 : ℝ)
      exact this.eventually_const_lt one_pos
    obtain ⟨q, ⟨h3, h4⟩, h5⟩ := ((lim.eventually_const_lt hc).and hb |>.and (eventually_gt_atTop 1)).exists
    have hl := log_pos h5
    refine ⟨(q, 1 + c / log q, θ), (dom_of_untied h ht K0).2 ⟨show (0 : ℝ) ≤ q by linarith, h4⟩, fun θ' c' => (hB θ' c').trans ?_⟩
    have e : c * ((S.logLik q (1 + c / log q) θ - edge S θ c) / (c / log q)) = (S.logLik q (1 + c / log q) θ - edge S θ c) * log q := by
      field_simp
    rw [e] at h3
    exact (sub_pos.1 (pos_of_mul_pos_left h3 hl.le)).le

variable {κ : Type*} [Fintype κ]

/-- **Corollary** to Theorem 4 of repair.rst: of items under Kijima I or II, one of which failed twice, with any covariates: given 1 to 3 there is a
highest point if `c = 0` or `c Δ > 0` at the highest point `(θ, c)` of `F`. -/
theorem repair_best_of_shift {R : Repair} (hR : R = .kijimaI ∨ R = .kijimaII) {I : κ → Item p} (hI : ∀ i, (I i).Legal)
    (hf : ∃ i, (I i).running = false ∨ 1 < (I i).gaps.length)
    (hz : ∀ θ : ℝ × (Fin p → ℝ), (∀ i, θ.1 + (I i).z ⬝ᵥ θ.2 = 0) → θ = 0) (h2 : Twice (ofItems R I)) (ht : ¬(ofItems R I).Tied)
    (hs : ¬(ofItems R I).Separates) (h1 : ∀ q, 0 ≤ q → ¬(ofItems R I).OneAge q) {θ : ℝ × (Fin p → ℝ)} {c : ℝ}
    (hB : ∀ θ' c', edge (ofItems R I) θ' c' ≤ edge (ofItems R I) θ c) (hc : c = 0 ∨ 0 < c * shift (ofItems R I) θ c) :
    (ofItems R I).HasBest (Set.Ici 0) (Set.Ioi 0) :=
  best_of_shift (ofItems_legal (by rcases hR with rfl | rfl <;> trivial) hI hf hz) ht h2 hs h1 hB hc

#print axioms slope_from_edge
#print axioms repair_best_of_shift

end Surpyval.RepairShift
