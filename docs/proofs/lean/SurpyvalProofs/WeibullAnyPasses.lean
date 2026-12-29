import SurpyvalProofs.WeibullAnyLook

/-!
# Places near a peak pass the test: Theorem 3

`docs/proofs/weibull_direct_any.rst`, Theorem 3.
-/

open Real Set Filter Topology

namespace Surpyval.WeibullAnyPasses

open WeibullAnyNear WeibullAnyNewton WeibullAnyNumbers WeibullAnyStretch WeibullAnyThird WeibullAnyLook

variable {rows : List Row}

/-- The form of `J` by its entries. -/
lemma form_entries (h : ∀ row ∈ rows, row.Legal) {x : ℝ × ℝ} (hx : x ∈ Shapes) (v : ℝ × ℝ) : -bend (value rows) x v v = jbb rows x * v.1 ^ 2 + 2 * jbf rows x * v.1 * v.2 + jff rows x * v.2 ^ 2 := by
  have e : v = v.1 • ((1 : ℝ), (0 : ℝ)) + v.2 • ((0 : ℝ), (1 : ℝ)) := by ext <;> simp
  have s := bend_symm shapes_open (value_smooth h) hx (1, 0) (0, 1)
  unfold jbb jbf jff
  set B := bend (value rows) x with hB
  have : B v v = B (1, 0) (1, 0) * v.1 ^ 2 + 2 * B (1, 0) (0, 1) * v.1 * v.2 + B (0, 1) (0, 1) * v.2 ^ 2 := by
    conv_lhs => rw [e]
    simp only [map_add, map_smul, add_apply, smul_apply, smul_eq_mul]
    rw [← s]; ring
  rw [this]; ring

/-- `J` is positive definite by two numbers. -/
lemma bends_of_entries (h : ∀ row ∈ rows, row.Legal) {x : ℝ × ℝ} (hx : x ∈ Shapes) (h1 : 0 < jff rows x) (h2 : 0 < jbb rows x * jff rows x - jbf rows x ^ 2) {v : ℝ × ℝ} (hv : v ≠ 0) : 0 < -bend (value rows) x v v := by
  rw [form_entries h hx]
  have key : jff rows x * (jbb rows x * v.1 ^ 2 + 2 * jbf rows x * v.1 * v.2 + jff rows x * v.2 ^ 2) = (jbb rows x * jff rows x - jbf rows x ^ 2) * v.1 ^ 2 + (jbf rows x * v.1 + jff rows x * v.2) ^ 2 := by ring
  refine (mul_pos_iff_of_pos_left h1).mp ?_
  rw [key]
  rcases eq_or_ne v.1 0 with e | e
  · have : v.2 ≠ 0 := fun c => hv (Prod.ext e c)
    rw [e]; have := mul_pos h1 h1; have := pow_pos (abs_pos.mpr ‹v.2 ≠ 0›) 2; rw [sq_abs] at this
    nlinarith
  · have : 0 < v.1 ^ 2 := by positivity
    have := mul_pos h2 this
    have := sq_nonneg (jbf rows x * v.1 + jff rows x * v.2)
    linarith

/-- Newton's step from the slopes. -/
lemma has_step (h : ∀ row ∈ rows, row.Legal) {x : ℝ × ℝ} (hx : x ∈ Shapes) (h2 : 0 < jbb rows x * jff rows x - jbf rows x ^ 2) : ∃ s, StepAt (value rows) x s := by
  have sy := bend_symm shapes_open (value_smooth h) hx (1, 0) (0, 1)
  set d := jbb rows x * jff rows x - jbf rows x ^ 2 with hd
  set g1 := slope (value rows) x (1, 0)
  set g2 := slope (value rows) x (0, 1)
  refine ⟨((g1 * jff rows x - g2 * jbf rows x) / d, (g2 * jbb rows x - g1 * jbf rows x) / d), fun w => ?_⟩
  have e : ∀ v : ℝ × ℝ, v = v.1 • ((1 : ℝ), (0 : ℝ)) + v.2 • ((0 : ℝ), (1 : ℝ)) := fun v => by ext <;> simp
  have a : ∀ v w : ℝ × ℝ, -bend (value rows) x v w = jbb rows x * v.1 * w.1 + jbf rows x * (v.1 * w.2 + v.2 * w.1) + jff rows x * v.2 * w.2 := fun v w => by
    conv_lhs => rw [e v, e w]
    simp only [map_add, map_smul, add_apply, smul_apply, smul_eq_mul]
    rw [← sy]; unfold jbb jbf jff; ring
  have b : slope (value rows) x w = g1 * w.1 + g2 * w.2 := by
    conv_lhs => rw [e w]
    simp only [map_add, map_smul, smul_eq_mul]; ring
  rw [a, b]
  have := h2.ne'
  field_simp
  rw [hd]; ring

/-- The length of Newton's step from the slopes. -/
lemma step_len (h : ∀ row ∈ rows, row.Legal) {x s : ℝ × ℝ} (hx : x ∈ Shapes) (h2 : 0 < jbb rows x * jff rows x - jbf rows x ^ 2) (hs : StepAt (value rows) x s) :
    len (value rows) x s = √((slope (value rows) x (1, 0) ^ 2 * jff rows x - 2 * slope (value rows) x (1, 0) * slope (value rows) x (0, 1) * jbf rows x + slope (value rows) x (0, 1) ^ 2 * jbb rows x) /
      (jbb rows x * jff rows x - jbf rows x ^ 2)) := by
  have e : s = s.1 • ((1 : ℝ), (0 : ℝ)) + s.2 • ((0 : ℝ), (1 : ℝ)) := by ext <;> simp
  have sy := bend_symm shapes_open (value_smooth h) hx (1, 0) (0, 1)
  have c : ∀ w, bend (value rows) x s w = s.1 * bend (value rows) x (1, 0) w + s.2 * bend (value rows) x (0, 1) w := fun w => by
    conv_lhs => rw [e]
    simp only [map_add, map_smul, add_apply, smul_apply, smul_eq_mul]
  have g1 : slope (value rows) x (1, 0) = jbb rows x * s.1 + jbf rows x * s.2 := by rw [← hs, c, ← sy]; unfold jbb jbf; ring
  have g2 : slope (value rows) x (0, 1) = jbf rows x * s.1 + jff rows x * s.2 := by rw [← hs, c]; unfold jbf jff; ring
  have k := form_entries h hx s
  unfold len size
  congr 1
  rw [eq_div_iff h2.ne', g1, g2]
  change -bend (value rows) x s s * _ = _
  rw [k]; ring

/-! ## What `Λ` is at the most -/

/-- `Λ` with 0.43, 0.42 and 1 for the `γ`. -/
noncomputable def rangedUp (rows : List Row) (x : ℝ × ℝ) (ρ p q : ℝ) : ℝ := 0.43 * Aof rows x ρ p q ^ 3 + 3 * 0.42 * Aof rows x ρ p q * Cof rows x ρ p q + 1 * Tof rows x ρ p q
noncomputable def LamUp (rows : List Row) (x : ℝ × ℝ) (ρ : ℝ) : ℝ :=
  sumRows rows fun row => row.n * (before rows x ρ row.l row.aliveAt + onEnd (fun q => rangedUp rows x ρ row.aliveAt q) row.goneBy + onEnd (fun r => rangedUp rows x ρ row.l r) row.r)

lemma ranged_up {x : ℝ × ℝ} {ρ p q : ℝ} (h : Asked rows x ρ) (hp : 0 ≤ p) (hpq : p < q) : ranged rows x ρ p q ≤ rangedUp rows x ρ p q := by
  obtain ⟨A0, C0, T0⟩ := h.parts_nonneg hp hpq
  have g3 : ∀ z z', gam3 z z' ≤ 0.43 := fun z z' => by unfold gam3; split; exacts [(min_le_left _ _).trans (min_le_left _ _), min_le_left _ _]
  have g2 : ∀ z z', gam2 z z' ≤ 0.42 := fun z z' => by unfold gam2; split; exacts [(min_le_left _ _).trans (min_le_left _ _), min_le_left _ _]
  have zl : 0 < zlo rows x ρ p q := mul_pos (z_pos hp hpq h.shape) (exp_pos _)
  unfold ranged rangedUp
  refine add_le_add (add_le_add (mul_le_mul_of_nonneg_right (g3 _ _) (pow_nonneg A0 3)) ?_) (mul_le_mul_of_nonneg_right (etaOf_lt_one zl).le T0)
  exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (g2 _ _) (by norm_num)) A0) C0

lemma sum_le {F G : Row → ℝ} {rows : List Row} (h : ∀ row ∈ rows, F row ≤ G row) : sumRows rows F ≤ sumRows rows G := List.sum_le_sum h

lemma lam_up {x : ℝ × ℝ} {ρ : ℝ} (h : Asked rows x ρ) : Lam rows x ρ ≤ LamUp rows x ρ := by
  refine sum_le fun row hr => ?_
  obtain ⟨hn, hl, hls, hstop, hlr, -⟩ := Row.parts (h.legal row hr)
  have ends : ∀ {p : ℝ} {e : WithTop ℝ}, 0 ≤ p → (p : WithTop ℝ) < e → onEnd (fun q => ranged rows x ρ p q) e ≤ onEnd (fun q => rangedUp rows x ρ p q) e := fun {p e} hp he => by
    induction e with
    | top => exact le_rfl
    | coe q => exact ranged_up h hp (WithTop.coe_lt_coe.mp he)
  exact mul_le_mul_of_nonneg_left (add_le_add (add_le_add le_rfl (ends (hl.trans hls) hstop)) (ends hl hlr)) hn.le

/-! ## It is continuous -/

section
variable {x : ℝ × ℝ}

lemma entries_cont (h : ∀ row ∈ rows, row.Legal) (hx : x ∈ Shapes) : ContinuousAt (jbb rows) x ∧ ContinuousAt (jbf rows) x ∧ ContinuousAt (jff rows) x ∧ ∀ v, ContinuousAt (fun y => slope (value rows) y v) x := by
  obtain ⟨-, d1, d2⟩ := slopes_at shapes_open (value_smooth h) hx
  have c := d2.continuousAt
  have a : ∀ v w : ℝ × ℝ, ContinuousAt (fun y => -bend (value rows) y v w) x := fun v w => ((c.clm_apply continuousAt_const).clm_apply continuousAt_const).neg
  exact ⟨a _ _, a _ _, a _ _, fun v => d1.continuousAt.clm_apply continuousAt_const⟩

variable (h : ∀ row ∈ rows, row.Legal) (hx : x ∈ Shapes) (h2 : 0 < jbb rows x * jff rows x - jbf rows x ^ 2)
include h hx h2

lemma beta_cont : ContinuousAt (fun y : (ℝ × ℝ) × ℝ => beta rows y.1) (x, 0) := by
  obtain ⟨a, b, c, -⟩ := entries_cont h hx
  have : ContinuousAt (beta rows) x := (c.div ((a.mul c).sub (b.pow 2)) h2.ne').sqrt
  exact ContinuousAt.comp (g := beta rows) (f := Prod.fst) this continuousAt_fst

lemma low_cont : ContinuousAt (fun y : (ℝ × ℝ) × ℝ => low rows y.1 y.2) (x, 0) ∧ low rows x 0 = x.1 :=
  ⟨(continuousAt_fst.fst).sub (continuousAt_snd.mul (beta_cont h hx h2)), by unfold low; ring⟩

lemma parts_cont {p q : ℝ} (hp : 0 ≤ p) (hpq : p < q) : ContinuousAt (fun y : (ℝ × ℝ) × ℝ => Aof rows y.1 y.2 p q) (x, 0) ∧ ContinuousAt (fun y : (ℝ × ℝ) × ℝ => Cof rows y.1 y.2 p q) (x, 0) ∧
    ContinuousAt (fun y : (ℝ × ℝ) × ℝ => Tof rows y.1 y.2 p q) (x, 0) ∧ ContinuousAt (fun y : (ℝ × ℝ) × ℝ => zhi rows y.1 y.2 p q) (x, 0) := by
  obtain ⟨a, b, c, -⟩ := entries_cont h hx
  have B := beta_cont h hx h2
  obtain ⟨l, l0⟩ := low_cont h hx h2
  have x0 : 0 < x.1 := hx
  have fst : ∀ {f : ℝ × ℝ → ℝ}, ContinuousAt f x → ContinuousAt (fun y : (ℝ × ℝ) × ℝ => f y.1) (x, 0) := fun {f} hf => ContinuousAt.comp (g := f) (f := Prod.fst) hf continuousAt_fst
  have V : ContinuousAt (fun y : (ℝ × ℝ) × ℝ => Vbar rows y.1 y.2 p q) (x, 0) :=
    ContinuousAt.comp (g := ageVar p q) (f := fun y : (ℝ × ℝ) × ℝ => low rows y.1 y.2) (by simp only [l0]; exact (hasDeriv_ageVar hp hpq x0).continuousAt) l
  have m : ContinuousAt (fun y : ℝ × ℝ => ageMean p q y.1) x := ContinuousAt.comp (g := ageMean p q) (f := Prod.fst) (hasDeriv_ageMean hp hpq x0).continuousAt continuousAt_fst
  have ac : ContinuousAt (fun y : ℝ × ℝ => across rows y (ageMean p q y.1)) x :=
    ((((m.pow 2).mul c).sub ((continuousAt_const.mul m).mul b)).add a).div ((a.mul c).sub (b.pow 2)) h2.ne'
  have R : ContinuousAt (fun y : (ℝ × ℝ) × ℝ => reach p q (low rows y.1 y.2)) (x, 0) := by
    have d : ContinuousAt (fun y : (ℝ × ℝ) × ℝ => 2 / low rows y.1 y.2) (x, 0) := continuousAt_const.div l (by change low rows x 0 ≠ 0; rw [l0]; exact x0.ne')
    unfold reach; split
    · exact continuousAt_const.min d
    · exact d
  have A : ContinuousAt (fun y : (ℝ × ℝ) × ℝ => Aof rows y.1 y.2 p q) (x, 0) := (fst ac.sqrt).add ((continuousAt_snd.mul (B.pow 2)).mul V)
  have z : ContinuousAt (zOf p q) x := (z_smooth hp hpq.le x0).continuousAt
  exact ⟨A, (B.pow 2).mul V, ((B.pow 3).mul R).mul V, (fst z).mul (continuousAt_snd.mul A).rexp⟩

lemma lamUp_cont : ContinuousAt (fun y : (ℝ × ℝ) × ℝ => LamUp rows y.1 y.2) (x, 0) := by
  have onEnds : ∀ {F : ℝ → (ℝ × ℝ) × ℝ → ℝ} {e : WithTop ℝ}, (∀ q : ℝ, e = q → ContinuousAt (F q) (x, 0)) → ContinuousAt (fun y => onEnd (fun q => F q y) e) (x, 0) := fun {F e} hF => by
    induction e with
    | top => exact continuousAt_const
    | coe q => exact hF q rfl
  have rg : ∀ {p q : ℝ}, 0 ≤ p → p < q → ContinuousAt (fun y : (ℝ × ℝ) × ℝ => rangedUp rows y.1 y.2 p q) (x, 0) := fun {p q} hp hpq => by
    obtain ⟨A, C, T, -⟩ := parts_cont h hx h2 hp hpq
    exact ((continuousAt_const.mul (A.pow 3)).add ((continuousAt_const.mul A).mul C)).add (continuousAt_const.mul T)
  have row : ∀ row ∈ rows, ContinuousAt (fun y : (ℝ × ℝ) × ℝ => row.n * (before rows y.1 y.2 row.l row.aliveAt + onEnd (fun q => rangedUp rows y.1 y.2 row.aliveAt q) row.goneBy + onEnd (fun r => rangedUp rows y.1 y.2 row.l r) row.r)) (x, 0) := fun row hr => by
    obtain ⟨hn, hl, hls, hstop, hlr, -⟩ := Row.parts (h row hr)
    have b : ContinuousAt (fun y : (ℝ × ℝ) × ℝ => before rows y.1 y.2 row.l row.aliveAt) (x, 0) := by
      rcases hls.eq_or_lt with e | hlt
      · have : (fun y : (ℝ × ℝ) × ℝ => before rows y.1 y.2 row.l row.aliveAt) = fun _ => 0 := by
          funext y; unfold before zhi zOf; rw [← e]; simp [hazSize]
        rw [this]; exact continuousAt_const
      · obtain ⟨A, C, T, Z⟩ := parts_cont h hx h2 hl hlt
        exact Z.mul (((A.pow 3).add ((continuousAt_const.mul A).mul C)).add T)
    refine continuousAt_const.mul ((b.add (onEnds (F := fun q y => rangedUp rows y.1 y.2 row.aliveAt q) fun q e => rg (hl.trans hls) (by have := hstop; rw [e] at this; exact WithTop.coe_lt_coe.mp this))).add
      (onEnds (F := fun r y => rangedUp rows y.1 y.2 row.l r) fun q e => rg hl (by have := hlr; rw [e] at this; exact WithTop.coe_lt_coe.mp this)))
  unfold LamUp
  generalize hG : (fun (row : Row) (y : (ℝ × ℝ) × ℝ) => row.n * (before rows y.1 y.2 row.l row.aliveAt + onEnd (fun q => rangedUp rows y.1 y.2 row.aliveAt q) row.goneBy + onEnd (fun r => rangedUp rows y.1 y.2 row.l r) row.r)) = G
  have key : ∀ l : List Row, (∀ row ∈ l, ContinuousAt (G row) (x, 0)) → ContinuousAt (fun y => sumRows l fun row => G row y) (x, 0) := fun l => by
    induction l with
    | nil => intro _; simpa [sumRows] using (continuousAt_const (y := (0 : ℝ)))
    | cons r l ih =>
      intro hl
      have e : (fun y => sumRows (r :: l) fun row => G row y) = fun y => G r y + sumRows l fun row => G row y := by funext y; simp [sumRows]
      rw [e]; exact (hl r List.mem_cons_self).add (ih fun s hs => hl s (List.mem_cons_of_mem _ hs))
  have := key rows fun r hr => by rw [← hG]; exact row r hr
  rw [← hG] at this; exact this
end

/-- **Theorem 3** of weibull_direct_any.rst. About each place `ps` with the slope 0 at which `J` is positive definite there is a neighbourhood, and a `ρ₁ > 0`, such that at each place `x` of it Newton's step `s` has `2 |s| ≤ ρ₁`, and for every `ρ > 0` from
`2 |s|` to `ρ₁` all that Theorem 1 asks holds with the `Λ` of Theorem 2. So `x` passes the test, with `ρ = 2 |s|` (`Λ |s| ≤ 1 / 4`). -/
theorem weibullAny_passes (h : ∀ row ∈ rows, row.Legal) {ps : ℝ × ℝ} (hps : ps ∈ Shapes) (h0 : slope (value rows) ps = 0) (hJ : ∀ v, v ≠ 0 → 0 < -bend (value rows) ps v v) :
    ∃ ρ₁, 0 < ρ₁ ∧ ∀ᶠ x in 𝓝 ps, ∃ s, StepAt (value rows) x s ∧ 2 * len (value rows) x s ≤ ρ₁ ∧
      (∀ ρ, 0 < ρ → 2 * len (value rows) x s ≤ ρ → ρ ≤ ρ₁ → Asked rows x ρ ∧ Near (value rows) Shapes x s ρ (Lam rows x ρ)) ∧ (s ≠ 0 → Lam rows x (2 * len (value rows) x s) * len (value rows) x s ≤ 1 / 4) := by
  have b0 : 0 < jff rows ps := hJ (0, 1) (by simp)
  have ask0 : ∃ ρ, Asked rows ps ρ := by
    have B : 0 ≤ beta rows ps := sqrt_nonneg _
    have p0 : 0 < ps.1 := hps
    refine ⟨ps.1 / (2 * (beta rows ps + 1)), h, hps, hJ, by positivity, ?_⟩
    have : ps.1 / (2 * (beta rows ps + 1)) * beta rows ps ≤ ps.1 / 2 := by
      rw [div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) two_pos]; nlinarith
    unfold low; linarith
  obtain ⟨_, a0⟩ := ask0
  have d0 := a0.det_pos.2
  obtain ⟨c1, c2, c3, c4⟩ := entries_cont h hps
  obtain ⟨lc, l0⟩ := low_cont h hps d0
  -- a bound of `Λ` near the peak and for small `ρ`
  set M := LamUp rows ps 0 + 1
  have ev1 : ∀ᶠ y : (ℝ × ℝ) × ℝ in 𝓝 (ps, 0), LamUp rows y.1 y.2 < M ∧ 0 < low rows y.1 y.2 := by
    refine ((lamUp_cont h hps d0).eventually (gt_mem_nhds (lt_add_one _))).and (lc.eventually (lt_mem_nhds ?_))
    simp only [l0]; exact hps
  rw [nhds_prod_eq, eventually_prod_iff] at ev1
  obtain ⟨pa, ha, pb, hb, both⟩ := ev1
  obtain ⟨r, r0, hr⟩ := Metric.eventually_nhds_iff.mp hb
  set ρ₁ := min (r / 2) (1 / (2 * (|M| + 1)))
  have ρ0 : 0 < ρ₁ := lt_min (by positivity) (by positivity)
  refine ⟨ρ₁, ρ0, ?_⟩
  -- the step is small near the peak
  have lenc : ContinuousAt (fun x => √((slope (value rows) x (1, 0) ^ 2 * jff rows x - 2 * slope (value rows) x (1, 0) * slope (value rows) x (0, 1) * jbf rows x + slope (value rows) x (0, 1) ^ 2 * jbb rows x) /
      (jbb rows x * jff rows x - jbf rows x ^ 2))) ps :=
    ((((((c4 (1, 0)).pow 2).mul c3).sub (((continuousAt_const.mul (c4 (1, 0))).mul (c4 (0, 1))).mul c2)).add (((c4 (0, 1)).pow 2).mul c1)).div ((c1.mul c3).sub (c2.pow 2)) d0.ne').sqrt
  have small := lenc.eventually (gt_mem_nhds (show √((slope (value rows) ps (1, 0) ^ 2 * jff rows ps - 2 * slope (value rows) ps (1, 0) * slope (value rows) ps (0, 1) * jbf rows ps + slope (value rows) ps (0, 1) ^ 2 * jbb rows ps) /
      (jbb rows ps * jff rows ps - jbf rows ps ^ 2)) < ρ₁ / 2 by rw [h0]; simpa using ρ0))
  filter_upwards [ha, small, shapes_open.mem_nhds hps, c3.eventually (lt_mem_nhds b0), ((c1.mul c3).sub (c2.pow 2)).eventually (lt_mem_nhds d0)] with x x1 x2 x3 x4 x5
  have bends : ∀ v, v ≠ 0 → 0 < -bend (value rows) x v v := fun v hv => bends_of_entries h x3 x4 x5 hv
  have ask : ∀ ρ, 0 < ρ → ρ ≤ ρ₁ → Asked rows x ρ ∧ Lam rows x ρ * ρ ≤ 1 / 2 := fun ρ h1 h2 => by
    have near : dist ρ 0 < r := by rw [Real.dist_eq, sub_zero, abs_of_pos h1]; exact (h2.trans (min_le_left _ _)).trans_lt (half_lt_self r0)
    obtain ⟨k1, k2⟩ := both x1 (hr near)
    have a : Asked rows x ρ := ⟨h, x3, bends, h1, k2⟩
    refine ⟨a, ?_⟩
    have b : Lam rows x ρ ≤ |M| + 1 := (lam_up a).trans (k1.le.trans ((le_abs_self M).trans (by linarith)))
    have c := h2.trans (min_le_right _ _)
    calc Lam rows x ρ * ρ ≤ (|M| + 1) * (1 / (2 * (|M| + 1))) := mul_le_mul b c h1.le (by positivity)
      _ = 1 / 2 := by field_simp
  -- the step
  obtain ⟨s, hs⟩ := has_step h x3 x5
  have sl := step_len h x3 x5 hs
  have s2 : 2 * len (value rows) x s ≤ ρ₁ := by rw [sl]; linarith
  refine ⟨s, hs, s2, fun ρ r1 r2 r3 => ⟨(ask ρ r1 r3).1, weibullAny_look (ask ρ r1 r3).1 hs r2 (ask ρ r1 r3).2⟩, fun s0 => ?_⟩
  have pos : 0 < len (value rows) x s := Real.sqrt_pos.mpr (bends s s0)
  have := (ask (2 * len (value rows) x s) (by linarith) s2).2
  linarith

end Surpyval.WeibullAnyPasses

#print axioms Surpyval.WeibullAnyPasses.weibullAny_passes
