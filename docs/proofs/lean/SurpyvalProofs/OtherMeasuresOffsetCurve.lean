import Mathlib

/-!
# The scale of the age that goes with an offset

`docs/proofs/other_measures.rst`, sections on offsets. `bentAge s d` is the page's `y_s(d) = log (1 + s d) / s`, and `d` for `s = 0`: the integral of `1 / (1 + s v)` from 0 to `d`. With `s = 1 / (m - γ)` and `d = x - m` it is the log of `x - γ`, moved and stretched.
-/

open Set Filter Topology Real

namespace Surpyval.OtherMeasuresOffsetCurve

noncomputable def bentAge (s d : ℝ) : ℝ := if s = 0 then d else log (1 + s * d) / s

@[simp] lemma bentAge_zero (d : ℝ) : bentAge 0 d = d := by simp [bentAge]
@[simp] lemma bentAge_at_zero (s : ℝ) : bentAge s 0 = 0 := by unfold bentAge; split_ifs <;> simp

lemma bentAge_slope {s d : ℝ} (h : 0 < 1 + s * d) : HasDerivAt (bentAge s) (1 / (1 + s * d)) d := by
  rcases eq_or_ne s 0 with rfl | hs
  · have e : bentAge 0 = fun d => d := funext bentAge_zero
    rw [e]; exact (hasDerivAt_id d).congr_deriv (by simp)
  · have e : bentAge s = fun d => log (1 + s * d) / s := funext fun d => by simp [bentAge, hs]
    rw [e]
    have k := ((((hasDerivAt_id d).const_mul s).const_add 1).log (by simpa using h.ne')).div_const s
    exact k.congr_deriv (by simp only [id, mul_one]; field_simp)

/-- The way between two places is between those of the two slopes. -/
lemma bentAge_way {s d e : ℝ} (hs : 0 ≤ s) (hd : 0 < 1 + s * d) (h : d < e) : (e - d) / (1 + s * e) ≤ bentAge s e - bentAge s d ∧ bentAge s e - bentAge s d ≤ (e - d) / (1 + s * d) := by
  have pos : ∀ v ∈ Icc d e, 0 < 1 + s * v := fun v hv => by have := mul_le_mul_of_nonneg_left hv.1 hs; linarith
  obtain ⟨c, hc, k⟩ := exists_hasDerivAt_eq_slope (bentAge s) (fun v => 1 / (1 + s * v)) h (fun v hv => (bentAge_slope (pos v hv)).continuousAt.continuousWithinAt) fun v hv => bentAge_slope (pos v (Ioo_subset_Icc_self hv))
  have w : 0 < e - d := sub_pos.2 h
  have k' : bentAge s e - bentAge s d = (e - d) / (1 + s * c) := by
    have := (eq_div_iff w.ne').1 k; rw [← this]; ring
  rw [k']
  have p1 := mul_le_mul_of_nonneg_left hc.1.le hs
  have p2 := mul_le_mul_of_nonneg_left hc.2.le hs
  have pc := pos c (Ioo_subset_Icc_self hc)
  exact ⟨div_le_div_of_nonneg_left w.le pc (by linarith), div_le_div_of_nonneg_left w.le hd (by linarith)⟩

lemma bentAge_rises {s d e : ℝ} (hs : 0 ≤ s) (hd : 0 < 1 + s * d) (h : d < e) : bentAge s d < bentAge s e := by
  have he : 0 < 1 + s * e := by have := mul_le_mul_of_nonneg_left h.le hs; linarith
  have := (bentAge_way hs hd h).1
  have := div_pos (sub_pos.2 h) he
  linarith

/-- For `s > 0` it is a log with a factor. -/
lemma bentAge_log {s d : ℝ} (hs : 0 < s) : bentAge s d = log (1 + s * d) / s := by simp [bentAge, hs.ne']

/-- The way between two places, for `s > 0`, is the log of a ratio. -/
lemma bentAge_ratio {s d e : ℝ} (hs : 0 < s) (hd : 0 < 1 + s * d) (he : 0 < 1 + s * e) : s * (bentAge s e - bentAge s d) = log ((1 + s * e) / (1 + s * d)) := by
  rw [bentAge_log hs, bentAge_log hs, log_div he.ne' hd.ne']; field_simp

/-- It is continuous in `s`, at 0 too, as long as the offset is before the age. -/
lemma bentAge_cont (d : ℝ) {s : ℝ} (h : 0 < 1 + s * d) : ContinuousAt (fun s => bentAge s d) s := by
  rcases eq_or_ne s 0 with rfl | hs
  · have k : HasDerivAt (fun s : ℝ => log (1 + s * d)) d 0 := by
      have := (((hasDerivAt_id (0:ℝ)).mul_const d).const_add 1).log (by simp)
      exact this.congr_deriv (by simp)
    have t := hasDerivAt_iff_tendsto_slope_zero.1 k
    simp only [zero_add, zero_mul, add_zero, log_one, sub_zero, smul_eq_mul] at t
    rw [← continuousWithinAt_compl_self, ContinuousWithinAt, bentAge_zero]
    refine t.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with v hv
    rw [bentAge, ite_eq_right (show v ≠ 0 from hv), inv_mul_eq_div]
  · have e : (fun s => bentAge s d) =ᶠ[𝓝 s] fun s => log (1 + s * d) / s := by filter_upwards [isOpen_ne.mem_nhds hs] with v hv; simp [bentAge, show v ≠ 0 from hv]
    refine ContinuousAt.congr ?_ e.symm
    exact ((by fun_prop : ContinuousAt (fun s : ℝ => 1 + s * d) s).log h.ne').div continuousAt_id hs

/-- With the offset `m - 1 / s` it is the log of the age from the offset on, moved and stretched. -/
lemma bentAge_offset {s m x : ℝ} (hs : 0 < s) (h : m - 1 / s < x) : 0 < 1 + s * (x - m) ∧ bentAge s (x - m) = (log (x - (m - 1 / s)) + log s) / s := by
  have e : 1 + s * (x - m) = (x - (m - 1 / s)) * s := by field_simp; ring
  have p := sub_pos.2 h
  exact ⟨by rw [e]; positivity, by rw [bentAge_log hs, e, log_mul p.ne' hs.ne']⟩

end Surpyval.OtherMeasuresOffsetCurve
