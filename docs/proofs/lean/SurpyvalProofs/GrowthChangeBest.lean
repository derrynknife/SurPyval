import SurpyvalProofs.GrowthChangeShares

/-!
# A change at a time: when there is a best fit

For Theorem 15 of `docs/proofs/growth.rst`, which is in `GrowthChangeExists.lean`. `strip_highest`: a function of a time, a number and a share has a highest value if it falls without end towards the open ends. `Place` is a time of the change with the failures that count before it, `share_highest` that `P` has a highest value there.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthChangeBest

open GrowthRates GrowthInflectionModel GrowthInflectionLimits GrowthChangeModel GrowthChangeShares

/-! ## A highest point on a strip -/

/-- What grows as a log and falls as a line. -/
lemma log_line {N m : ℝ} (hN : 0 ≤ N) (hm : 0 < m) : ∃ C, ∀ u, 0 ≤ u → N * log (1 + u) - m * u ≤ C - m / 2 * u := by
  set ε := m / (2 * (N + 1)) with eε
  have ε0 : 0 < ε := by positivity
  refine ⟨m / 2 + N * (-1 - log ε), fun u hu => ?_⟩
  have a : log (1 + u) ≤ ε * (1 + u) - 1 - log ε := by
    have := log_le_sub_one_of_pos (mul_pos ε0 (by linarith : 0 < 1 + u))
    rw [log_mul ε0.ne' (by linarith)] at this; linarith
  have b := mul_le_mul_of_nonneg_left a hN
  have c : N * ε ≤ m / 2 := by rw [eε, mul_div_assoc', div_le_iff₀ (by positivity)]; nlinarith
  have d := mul_le_mul_of_nonneg_right c (by linarith : 0 ≤ 1 + u)
  linarith

/-- A function of a time from `a` to `b`, a number `v` in a closed set and a share `p` between 0 and 1, that falls without end as `p` goes to 0 or 1 and as `v` goes away, has a highest value. -/
theorem strip_highest {f : ℝ × ℝ × ℝ → ℝ} {a b : ℝ} (hab : a ≤ b) {V : Set ℝ} (hV : IsClosed V) {v₀ : ℝ} (h0 : v₀ ∈ V) (hc : ContinuousOn f (Icc a b ×ˢ V ×ˢ Ioo 0 1)) {C α β N m : ℝ} (hα : 0 < α) (hβ : 0 < β) (hN : 0 ≤ N) (hm : 0 < m)
    (bound : ∀ t ∈ Icc a b, ∀ v ∈ V, ∀ p ∈ Ioo (0:ℝ) 1, f (t, v, p) ≤ C + α * log p + β * log (1 - p) + (N * log (1 + |v|) - m * |v|)) :
    ∃ t ∈ Icc a b, ∃ v ∈ V, ∃ p ∈ Ioo (0:ℝ) 1, ∀ t' ∈ Icc a b, ∀ v' ∈ V, ∀ p' ∈ Ioo (0:ℝ) 1, f (t', v', p') ≤ f (t, v, p) := by
  obtain ⟨C₁, h1⟩ := log_line hN hm
  set c := f (a, v₀, 1 / 2) with ec
  set B := C + C₁ with eB
  set M := max |v₀| (2 * (B - c) / m) with eM
  set δ := min (1 / 4) (min (exp ((c - B) / α)) (exp ((c - B) / β))) with eδ
  have δ0 : 0 < δ := lt_min (by norm_num) (lt_min (exp_pos _) (exp_pos _))
  have δ4 : δ ≤ 1 / 4 := min_le_left _ _
  have le : ∀ t ∈ Icc a b, ∀ v ∈ V, ∀ p ∈ Ioo (0:ℝ) 1, f (t, v, p) ≤ B + α * log p + β * log (1 - p) - m / 2 * |v| := fun t ht v hv p hp => by
    have := bound t ht v hv p hp; have := h1 |v| (abs_nonneg v); linarith
  have out : ∀ t ∈ Icc a b, ∀ v ∈ V, ∀ p ∈ Ioo (0:ℝ) 1, M < |v| ∨ p < δ ∨ 1 - δ < p → f (t, v, p) ≤ c := fun t ht v hv p hp hh => by
    have l1 := mul_nonpos_of_nonneg_of_nonpos hα.le (log_nonpos hp.1.le hp.2.le)
    have l2 := mul_nonpos_of_nonneg_of_nonpos hβ.le (log_nonpos (sub_pos.2 hp.2).le (by linarith [hp.1] : 1 - p ≤ 1))
    have l3 := mul_nonneg (half_pos hm).le (abs_nonneg v)
    have := le t ht v hv p hp
    rcases hh with e | e | e
    · have g := (le_max_right _ _).trans_lt e
      rw [div_lt_iff₀ hm] at g; linarith
    · have : log p ≤ (c - B) / α := by rw [log_le_iff_le_exp hp.1]; exact e.le.trans ((min_le_right _ _).trans (min_le_left _ _))
      rw [le_div_iff₀ hα] at this; linarith
    · have : log (1 - p) ≤ (c - B) / β := by rw [log_le_iff_le_exp (sub_pos.2 hp.2)]; exact (by linarith : 1 - p ≤ δ).trans ((min_le_right _ _).trans (min_le_right _ _))
      rw [le_div_iff₀ hβ] at this; linarith
  set K := Icc a b ×ˢ ((V ∩ Icc (-M) M) ×ˢ Icc δ (1 - δ)) with eK
  have hK : IsCompact K := isCompact_Icc.prod ((isCompact_Icc.inter_left hV).prod isCompact_Icc)
  have sub : K ⊆ Icc a b ×ˢ V ×ˢ Ioo 0 1 := fun q hq => ⟨hq.1, hq.2.1.1, δ0.trans_le hq.2.2.1, by linarith [hq.2.2.2]⟩
  have m0 : ((a, v₀, 1 / 2) : ℝ × ℝ × ℝ) ∈ K := ⟨left_mem_Icc.2 hab, ⟨h0, abs_le.1 (le_max_left _ _)⟩, by show δ ≤ 1 / 2; linarith, by show (1/2:ℝ) ≤ 1 - δ; linarith⟩
  obtain ⟨⟨t, v, p⟩, hq, top⟩ := hK.exists_isMaxOn ⟨_, m0⟩ (hc.mono sub)
  have top := isMaxOn_iff.1 top
  refine ⟨t, hq.1, v, hq.2.1.1, p, (sub hq).2.2, fun t' ht' v' hv' p' hp' => ?_⟩
  by_cases hi : |v'| ≤ M ∧ δ ≤ p' ∧ p' ≤ 1 - δ
  · exact top (t', v', p') ⟨ht', ⟨hv', abs_le.1 hi.1⟩, hi.2⟩
  · refine (out t' ht' v' hv' p' hp' ?_).trans (top _ m0)
    by_contra hn
    push Not at hn
    exact hi hn

/-! ## The bound -/

/-- `w(v)` rises as a log, and seen from the other end falls by `v` besides. -/
lemma ww_log {v : ℝ} (hv : 0 ≤ v) : ww v ≤ log (1 + v) := by
  rcases hv.eq_or_lt with rfl | h
  · rw [ww_zero, add_zero, log_one]
  have e : exp (-v) < 1 := Real.exp_lt_one_iff.2 (by linarith)
  have g : 1 / (1 + v) ≤ (1 - exp (-v)) / v := by
    have a := add_one_le_exp v
    have x : exp (-v) * exp v = 1 := by rw [← exp_add]; simp
    have b : exp (-v) * (1 + v) ≤ 1 := by rw [← x]; exact mul_le_mul_of_nonneg_left (by linarith) (exp_pos _).le
    rw [div_le_div_iff₀ (by linarith) h]; linarith
  have := log_le_log (by positivity) g
  rw [one_div, log_inv] at this
  rw [ww_eq h.ne']; linarith

variable {ι : Type*} [Fintype ι] {D : OneSystem ι}

/-- A time of the change, `E` the failures that count before it, some and not all. -/
structure Place (D : OneSystem ι) (E : Finset ι) (τ : ℝ) : Prop where
  after : D.s < τ
  till : τ < D.T
  early : ∀ i ∈ E, D.x i ≤ τ
  late : ∀ i ∉ E, τ ≤ D.x i
  some : ∃ i, i ∈ E
  other : ∃ i, i ∉ E

section
variable {E : Finset ι} {τ : ℝ} (h : D.Legal) (pl : Place D E τ)
include h pl

lemma counts_pos : 0 < D.many E ∧ 0 < D.N - D.many E := by
  classical
  obtain ⟨i, hi⟩ := pl.some
  obtain ⟨j, hj⟩ := pl.other
  have e := many_add (D := D) E
  have a : 0 < D.many E := Finset.sum_pos (fun i _ => h.m_pos i) ⟨i, hi⟩
  have b : 0 < D.many Eᶜ := Finset.sum_pos (fun i _ => h.m_pos i) ⟨j, Finset.mem_compl.2 hj⟩
  exact ⟨a, by linarith⟩

lemma a1_pos : 0 < aa1 D E τ := by
  classical
  have u := sub_pos.2 pl.after
  have e := many_add (D := D) E
  refine div_pos (add_pos_of_nonneg_of_pos (Finset.sum_nonneg fun i _ => mul_nonneg (h.m_pos i).le (sub_nonneg.2 (h.x_in i).1)) (mul_pos ?_ u)) u
  have := (counts_pos h pl).2; linarith

lemma a2_nonneg : 0 ≤ aa2 D E τ := by
  classical
  exact div_nonneg (Finset.sum_nonneg fun i hi => mul_nonneg (h.m_pos i).le (sub_nonneg.2 (pl.late i (Finset.mem_compl.1 hi)))) (sub_pos.2 pl.till).le

lemma a2_pos (later : ∃ i, i ∉ E ∧ τ < D.x i) : 0 < aa2 D E τ := by
  classical
  obtain ⟨i, hi, l⟩ := later
  exact div_pos (Finset.sum_pos' (fun i hi => mul_nonneg (h.m_pos i).le (sub_nonneg.2 (pl.late i (Finset.mem_compl.1 hi)))) ⟨i, Finset.mem_compl.2 hi, mul_pos (h.m_pos i) (sub_pos.2 l)⟩) (sub_pos.2 pl.till)

lemma a1_from_end : D.N - aa1 D E τ = (∑ i ∈ E, D.m i * (τ - D.x i)) / (τ - D.s) := by
  classical
  have u := (sub_pos.2 pl.after).ne'
  have e := many_add (D := D) E
  have : ∑ i ∈ E, D.m i * (τ - D.x i) = D.many E * (τ - D.s) - ∑ i ∈ E, D.m i * (D.x i - D.s) := by
    unfold OneSystem.many; rw [Finset.sum_mul, ← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
  unfold aa1 A1; rw [this, ← e]; field_simp; ring

lemma a1_below (bef : ∃ i ∈ E, D.x i < τ) : 0 < D.N - aa1 D E τ := by
  rw [a1_from_end h pl]
  obtain ⟨i, hi, l⟩ := bef
  exact div_pos (Finset.sum_pos' (fun i hi => mul_nonneg (h.m_pos i).le (sub_nonneg.2 (pl.early i hi))) ⟨i, hi, mul_pos (h.m_pos i) (sub_pos.2 l)⟩) (sub_pos.2 pl.after)

lemma a2_below : 0 < D.N - aa2 D E τ := by
  classical
  have u := sub_pos.2 pl.till
  have e := many_add (D := D) E
  have : aa2 D E τ ≤ D.many Eᶜ := by
    unfold aa2; rw [div_le_iff₀ u]; unfold A2 OneSystem.many; rw [Finset.sum_mul]
    exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (by linarith [(h.x_in i).2]) (h.m_pos i).le
  linarith [(counts_pos h pl).1]

/-- `P` falls as `p` goes to 0 or 1 and as `v` grows; and as it goes to minus infinity, if some failure is before the change. -/
lemma share_bound {m : ℝ} (m1 : m ≤ aa1 D E τ) (m2 : m ≤ aa2 D E τ) {v p : ℝ} (hp : p ∈ Ioo (0:ℝ) 1) (hv : 0 ≤ v ∨ (m ≤ D.N - aa1 D E τ ∧ m ≤ D.N - aa2 D E τ)) :
    shareP D E τ v p ≤ fixedC D E τ + D.many E * log p + (D.N - D.many E) * log (1 - p) + (D.N * log (1 + |v|) - m * |v|) := by
  have q := sub_pos.2 hp.2
  have N := (N_pos h).le
  unfold shareP bracket
  rcases le_total 0 v with l | l
  · rw [abs_of_nonneg l]
    have a := mul_le_mul_of_nonneg_left (ww_log l) N
    have b := mul_le_mul_of_nonneg_left (show m ≤ p * aa1 D E τ + (1 - p) * aa2 D E τ by nlinarith [mul_le_mul_of_nonneg_left m1 hp.1.le, mul_le_mul_of_nonneg_left m2 q.le]) l
    linarith
  · rcases hv with e | ⟨m3, m4⟩
    · have : v = 0 := le_antisymm l e
      subst this; rw [ww_zero, abs_zero, add_zero, log_one]; linarith
    rw [abs_of_nonpos l]
    have x := ww_neg (-v)
    rw [neg_neg] at x
    have a := mul_le_mul_of_nonneg_left (ww_log (neg_nonneg.2 l)) N
    have b := mul_le_mul_of_nonneg_left (show m ≤ p * (D.N - aa1 D E τ) + (1 - p) * (D.N - aa2 D E τ) by nlinarith [mul_le_mul_of_nonneg_left m3 hp.1.le, mul_le_mul_of_nonneg_left m4 q.le]) (neg_nonneg.2 l)
    rw [x]; linarith

lemma share_cont : ContinuousOn (fun q : ℝ × ℝ × ℝ => shareP D E τ q.2.1 q.2.2) (Icc τ τ ×ˢ univ ×ˢ Ioo 0 1) := by
  rintro ⟨t, v, p⟩ ⟨-, -, hp⟩
  have a : p ≠ 0 := hp.1.ne'
  have b : 1 - p ≠ 0 := (sub_pos.2 hp.2).ne'
  have c1 : ContinuousAt (fun q : ℝ × ℝ × ℝ => log q.2.2) (t, v, p) := (by fun_prop : ContinuousAt (fun q : ℝ × ℝ × ℝ => q.2.2) (t, v, p)).log a
  have c2 : ContinuousAt (fun q : ℝ × ℝ × ℝ => log (1 - q.2.2)) (t, v, p) := (by fun_prop : ContinuousAt (fun q : ℝ × ℝ × ℝ => 1 - q.2.2) (t, v, p)).log b
  have c3 : Continuous (fun q : ℝ × ℝ × ℝ => q.2.1 * (q.2.2 * aa1 D E τ + (1 - q.2.2) * aa2 D E τ)) := by fun_prop
  have c4 : ContinuousAt (fun q : ℝ × ℝ × ℝ => ww q.2.1) (t, v, p) := by
    have e : ContinuousAt (fun q : ℝ × ℝ × ℝ => ee (-q.2.1) 1) (t, v, p) := ee_tend (by fun_prop : Continuous fun q : ℝ × ℝ × ℝ => -q.2.1).continuousAt tendsto_const_nhds
    exact (e.log (ee_pos _ one_pos).ne').neg
  exact ((((c1.const_mul _).add (c2.const_mul _)).sub c3.continuousAt).add ((c4.const_mul _)) |>.add continuousAt_const).continuousWithinAt

/-- At one time: the highest over a closed set of `v`. -/
lemma share_highest {V : Set ℝ} (hV : IsClosed V) (h0 : (0:ℝ) ∈ V) (later : ∃ i, i ∉ E ∧ τ < D.x i) (hv : V ⊆ Ici 0 ∨ ∃ i ∈ E, D.x i < τ) :
    ∃ v ∈ V, ∃ p ∈ Ioo (0:ℝ) 1, ∀ v' ∈ V, ∀ p' ∈ Ioo (0:ℝ) 1, shareP D E τ v' p' ≤ shareP D E τ v p := by
  obtain ⟨n1, n2⟩ := counts_pos h pl
  have p1 := a1_pos h pl
  have p2 := a2_pos h pl later
  have p4 := a2_below h pl
  have go : ∀ m, 0 < m → m ≤ aa1 D E τ → m ≤ aa2 D E τ → (∀ v ∈ V, 0 ≤ v ∨ (m ≤ D.N - aa1 D E τ ∧ m ≤ D.N - aa2 D E τ)) → ∃ v ∈ V, ∃ p ∈ Ioo (0:ℝ) 1, ∀ v' ∈ V, ∀ p' ∈ Ioo (0:ℝ) 1, shareP D E τ v' p' ≤ shareP D E τ v p := fun m m0 m1 m2 mv => by
    obtain ⟨t, -, v, hv, p, hp, top⟩ := strip_highest (f := fun q : ℝ × ℝ × ℝ => shareP D E τ q.2.1 q.2.2) (le_refl τ) hV h0 ((share_cont h pl).mono (prod_mono_right (prod_mono_left (subset_univ _)))) n1 n2 (N_pos h).le m0
      fun t _ v hv p hp => share_bound h pl m1 m2 hp (mv v hv)
    exact ⟨v, hv, p, hp, fun v' hv' p' hp' => top τ ⟨le_rfl, le_rfl⟩ v' hv' p' hp'⟩
  rcases hv with e | e
  · exact go (min (aa1 D E τ) (aa2 D E τ)) (lt_min p1 p2) (min_le_left _ _) (min_le_right _ _) fun v hv => Or.inl (e hv)
  · have p3 := a1_below h pl e
    exact go (min (min (aa1 D E τ) (aa2 D E τ)) (min (D.N - aa1 D E τ) (D.N - aa2 D E τ))) (lt_min (lt_min p1 p2) (lt_min p3 p4)) ((min_le_left _ _).trans (min_le_left _ _)) ((min_le_left _ _).trans (min_le_right _ _))
      fun v _ => Or.inr ⟨(min_le_right _ _).trans (min_le_left _ _), (min_le_right _ _).trans (min_le_right _ _)⟩
end

end Surpyval.GrowthChangeBest
