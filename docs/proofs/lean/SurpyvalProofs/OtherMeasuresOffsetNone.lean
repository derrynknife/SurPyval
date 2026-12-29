import SurpyvalProofs.DirectSpacingsFit

/-!
# Spacings: no best Weibull, LogNormal or LogLogistic with an offset

`docs/proofs/other_measures.rst`, Theorem 11. If two or more units failed at the first age and none was found failed before it, members that start ever nearer to it have a product of spacings without an upper limit.
-/

open Set Filter Topology Real

namespace Surpyval.OtherMeasuresOffsetNone

open Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsFit

/-- The distribution function of a family from the offset `γ` on, and its density. -/
noncomputable def F (D : Family) (γ mu sigma x : ℝ) : ℝ := if γ < x then D.ff mu sigma (x - γ) else 0
noncomputable def f (D : Family) (γ mu sigma x : ℝ) : ℝ := if γ < x then D.df mu sigma (x - γ) else 0

/-- The log of the product of spacings. -/
noncomputable def measure (D : Family) (d : Data) (γ mu sigma : ℝ) : ℝ := d.measure (F D γ mu sigma) (f D γ mu sigma)

/-- What falls no faster than the log of `L`. -/
def Mild (g : ℝ → ℝ) : Prop := ∃ C, ∀ᶠ L in atTop, -(C * (1 + log L)) ≤ g L

namespace Mild

variable {g h : ℝ → ℝ}

lemma const (c : ℝ) : Mild fun _ => c := ⟨|c|, by
  filter_upwards [eventually_ge_atTop 1] with L hL
  have := log_nonneg hL
  have := neg_abs_le c
  nlinarith [abs_nonneg c, mul_nonneg (abs_nonneg c) (log_nonneg hL)]⟩

lemma add (hg : Mild g) (hh : Mild h) : Mild fun L => g L + h L := by
  obtain ⟨C, a⟩ := hg
  obtain ⟨C', b⟩ := hh
  exact ⟨C + C', by filter_upwards [a, b] with L h1 h2; linarith⟩

lemma mul {m : ℝ} (hm : 0 ≤ m) (hg : Mild g) : Mild fun L => m * g L := by
  obtain ⟨C, a⟩ := hg
  exact ⟨m * C, by filter_upwards [a] with L h1; have := mul_le_mul_of_nonneg_left h1 hm; linarith⟩

lemma sum {ι : Type*} (s : Finset ι) {g : ι → ℝ → ℝ} (h : ∀ i, Mild (g i)) : Mild fun L => ∑ i ∈ s, g i L := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using const 0
  | insert i s hi ih => simp only [Finset.sum_insert hi]; exact (h i).add ih

lemma of_le (hh : Mild h) (hle : ∀ᶠ L in atTop, h L ≤ g L) : Mild g := by
  obtain ⟨C, a⟩ := hh
  exact ⟨C, by filter_upwards [a, hle] with L h1 h2 using h1.trans h2⟩

/-- A constant times `1 / L`, in the log. -/
lemma log_share {c : ℝ} (hc : 0 < c) : Mild fun L => log (c * (1 / L)) := by
  have m : Mild fun L => -log L := ⟨1, .of_forall fun L => by linarith⟩
  refine ((const (log c)).add m).of_le ?_
  filter_upwards [eventually_gt_atTop 0] with L hL
  rw [log_mul hc.ne' (by positivity), one_div, log_inv]

end Mild

variable (K : Law)

/-- Between -1 and 1 the density is at least some number above 0. -/
lemma dens_least : ∃ c, 0 < c ∧ ∀ w ∈ Icc (-1:ℝ) 1, c ≤ K.phi w := by
  obtain ⟨m, -, hm⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.2 (by norm_num : (-1:ℝ) ≤ 1)) K.cont_phi.continuousOn
  exact ⟨K.phi m, exp_pos _, fun w hw => hm hw⟩

lemma way_least {c : ℝ} (hc : ∀ w ∈ Icc (-1:ℝ) 1, c ≤ K.phi w) {p q : ℝ} (hp : -1 ≤ p) (h : p < q) (hq : q ≤ 1) : c * (q - p) ≤ K.F q - K.F p := by
  obtain ⟨w, hw, e⟩ := exists_hasDerivAt_eq_slope K.F K.phi h (fun z _ => (K.hasDerivAt_F z).continuousAt.continuousWithinAt) fun z _ => K.hasDerivAt_F z
  have := hc w ⟨hp.trans hw.1.le, hw.2.le.trans hq⟩
  rw [e, le_div_iff₀ (sub_pos.2 h)] at this; exact this

/-- **Theorem 11** of other_measures.rst. Let two or more units have failed at the first age, and none been found failed before it. Then a Weibull, LogNormal or LogLogistic with an offset has no best answer by spacings: its members reach above any number. -/
theorem offset_no_limit {D : Family} (hD : D.logs = true) (d : Data) (h2 : 2 ≤ d.n 0) (hf : ∀ c, d.runs c = false → d.x 0 ≤ d.age c) (M : ℝ) :
    ∃ γ mu sigma, γ < d.x 0 ∧ 0 < sigma ∧ M < measure D d γ mu sigma := by
  set K := D.law
  set γ : ℝ → ℝ := fun L => d.x 0 - exp (-L) with hγ
  have line : ∀ x, D.line x = log x := fun x => by simp [Family.line, hD]
  have dline : ∀ x, D.dline x = 1 / x := fun x => by simp [Family.dline, hD]
  -- the place of an age
  set z : ℝ → ℝ → ℝ := fun x L => log (x - γ L) / L with hz
  have eF : ∀ {x L}, γ L < x → F D (γ L) 0 L x = K.F (z x L) := fun {x L} h => by simp only [F, h, if_true, Family.ff, line, sub_zero, hz, K]
  have ef : ∀ {x L}, γ L < x → f D (γ L) 0 L x = K.phi (z x L) * (1 / L) * (1 / (x - γ L)) := fun {x L} h => by simp only [f, h, if_true, Family.df, line, dline, sub_zero, hz, K]; ring
  have before : ∀ {x}, d.x 0 ≤ x → ∀ L, γ L < x := fun {x} hx L => by simp only [hγ]; linarith [exp_pos (-L)]
  have z0 : ∀ L, 0 < L → z (d.x 0) L = -1 := fun L hL => by simp only [hz, hγ, sub_sub_cancel, log_exp]; field_simp
  have zup : ∀ {x y L}, 0 < L → γ L < x → x < y → z x L < z y L := fun {x y L} hL h1 h2 => div_lt_div_of_pos_right (log_lt_log (sub_pos.2 h1) (by linarith)) hL
  have zlow : ∀ {x L}, 0 < L → d.x 0 ≤ x → -1 ≤ z x L := fun {x L} hL hx => by
    rcases hx.eq_or_lt with e | e
    · rw [← e, z0 L hL]
    · rw [← z0 L hL]; exact (zup hL (before le_rfl L) e).le
  -- in the end all ages have a place below 1
  have ztop : ∀ x, ∀ᶠ L in atTop, γ L < x → z x L ≤ 1 := fun x => by
    filter_upwards [eventually_gt_atTop 0, eventually_ge_atTop (|x - d.x 0| + 1)] with L hL h1 h
    simp only [hz]
    rw [div_le_one hL]
    have p := sub_pos.2 h
    have e1 : exp (-L) ≤ 1 := exp_le_one_iff.2 (by linarith)
    have : x - γ L ≤ |x - d.x 0| + 1 := by simp only [hγ]; linarith [le_abs_self (x - d.x 0)]
    linarith [log_le_sub_one_of_pos p]
  obtain ⟨c, c0, hc⟩ := dens_least K
  have S1 : 0 < 1 - K.F 1 := by linarith [K.F_add_S 1, K.S_pos 1]
  have S1' : 1 - K.F 1 ≤ 1 := by linarith [K.F_pos 1]
  -- lasting past any age
  have runs : ∀ x, Mild fun L => log (1 - F D (γ L) 0 L x) := fun x => by
    refine (Mild.const (log (1 - K.F 1))).of_le ?_
    filter_upwards [ztop x] with L h1
    refine log_le_log S1 ?_
    by_cases h : γ L < x
    · rw [eF h]; linarith [K.F_strictMono.monotone (h1 h)]
    · simp only [F, h, if_false]; linarith
  have found : ∀ x, d.x 0 ≤ x → Mild fun L => log (F D (γ L) 0 L x) := fun x hx => by
    refine (Mild.const (log (K.F (-1)))).of_le ?_
    filter_upwards [eventually_gt_atTop 0] with L hL
    rw [eF (before hx L)]
    exact log_le_log (K.F_pos _) (K.F_strictMono.monotone (zlow hL hx))
  have lo : ∀ j, d.x 0 ≤ d.x j := fun j => d.ordered.monotone (Fin.zero_le j)
  -- the other spacings: a number over `L`
  have ranges : ∀ j : Fin d.k, Mild fun L => log (F D (γ L) 0 L (d.x j.succ) - F D (γ L) 0 L (d.x j.castSucc)) := fun j => by
    have hj : d.x j.castSucc < d.x j.succ := d.ordered Fin.castSucc_lt_succ
    set w := d.x j.castSucc - d.x 0 + 1
    have w0 : 0 < w := by have := lo j.castSucc; simp only [w]; linarith
    set δ := log (1 + (d.x j.succ - d.x j.castSucc) / w)
    have δ0 : 0 < δ := log_pos (by have := div_pos (sub_pos.2 hj) w0; linarith)
    refine (Mild.log_share (mul_pos c0 δ0)).of_le ?_
    filter_upwards [eventually_gt_atTop 0, ztop (d.x j.succ)] with L hL h1
    have g1 := before (lo j.castSucc) L
    have g2 := before (lo j.succ) L
    rw [eF g1, eF g2]
    refine log_le_log (by positivity) (le_trans ?_ (way_least K hc (zlow hL (lo _)) (zup hL g1 hj) (h1 g2)))
    rw [mul_assoc]
    refine mul_le_mul_of_nonneg_left ?_ c0.le
    simp only [hz]
    rw [← sub_div, mul_one_div]
    refine div_le_div_of_nonneg_right ?_ hL.le
    have p1 := sub_pos.2 g1
    have p2 := sub_pos.2 g2
    rw [← log_div p2.ne' p1.ne']
    refine log_le_log (by have := div_pos (sub_pos.2 hj) w0; linarith) ?_
    have e1 : exp (-L) ≤ 1 := exp_le_one_iff.2 (by linarith)
    have pw : d.x j.castSucc - γ L ≤ w := by simp only [hγ, w]; linarith
    have e : (d.x j.succ - γ L) / (d.x j.castSucc - γ L) = 1 + (d.x j.succ - d.x j.castSucc) / (d.x j.castSucc - γ L) := by field_simp; ring
    rw [e]
    have := div_le_div_of_nonneg_left (sub_pos.2 hj).le p1 pw
    linarith
  -- the later ties
  have ties : ∀ j, d.x 0 < d.x j → Mild fun L => log (f D (γ L) 0 L (d.x j)) := fun j hj => by
    set w := d.x j - d.x 0 + 1
    have w0 : 0 < w := by simp only [w]; linarith
    refine (Mild.log_share (div_pos c0 w0)).of_le ?_
    filter_upwards [eventually_gt_atTop 0, ztop (d.x j)] with L hL h1
    have g := before hj.le L
    rw [ef g]
    refine log_le_log (by positivity) ?_
    have e1 : exp (-L) ≤ 1 := exp_le_one_iff.2 (by linarith)
    have p := sub_pos.2 g
    have pw : d.x j - γ L ≤ w := by simp only [hγ, w]; linarith
    have a := hc _ ⟨zlow hL hj.le, h1 g⟩
    have b := one_div_le_one_div_of_le p pw
    calc c / w * (1 / L) = c * (1 / L) * (1 / w) := by ring
      _ ≤ K.phi (z (d.x j) L) * (1 / L) * (1 / (d.x j - γ L)) := mul_le_mul (mul_le_mul_of_nonneg_right a (by positivity)) b (by positivity) (mul_nonneg (exp_pos _).le (by positivity))
  -- all but the ties at the first age
  have n1 : ∀ j, 0 ≤ (d.n j : ℝ) - 1 := fun j => by have : (1:ℝ) ≤ d.n j := by exact_mod_cast d.some_failed j
                                                    linarith
  have rest : Mild fun L => log (F D (γ L) 0 L (d.x 0)) + ∑ j : Fin d.k, log (F D (γ L) 0 L (d.x j.succ) - F D (γ L) 0 L (d.x j.castSucc)) + log (1 - F D (γ L) 0 L (d.x (Fin.last d.k))) +
      (((d.n 0 : ℝ) - 1) * log (K.phi (-1) * (1 / L)) + ∑ j : Fin d.k, ((d.n j.succ : ℝ) - 1) * log (f D (γ L) 0 L (d.x j.succ))) +
      ∑ c, d.m c * if d.runs c then log (1 - F D (γ L) 0 L (d.age c)) else log (F D (γ L) 0 L (d.age c)) := by
    refine ((((found _ le_rfl).add (Mild.sum _ ranges)).add (runs _)).add (((Mild.log_share (exp_pos _)).mul (n1 0)).add (Mild.sum _ fun j => (ties _ (d.ordered (Fin.succ_pos j))).mul (n1 _)))).add (Mild.sum _ fun c => ?_)
    refine Mild.mul (d.some_seen c).le ?_
    cases hr : d.runs c
    · simpa using found _ (hf c hr)
    · simpa using runs (d.age c)
  obtain ⟨C, hC⟩ := rest
  -- `(n - 1) L` beats `C (1 + log L)`
  have n2 : (1:ℝ) ≤ (d.n 0 : ℝ) - 1 := by have : (2:ℝ) ≤ d.n 0 := by exact_mod_cast h2
                                          linarith
  have grow : Tendsto (fun L : ℝ => L - C * (1 + log L)) atTop atTop := by
    have o := (isLittleO_log_id_atTop.const_mul_left C).def (show (0:ℝ) < 1 / 2 by norm_num)
    refine tendsto_atTop_mono' _ ?_ (tendsto_atTop_add_const_right atTop (-C) (tendsto_id.const_mul_atTop (show (0:ℝ) < 1 / 2 by norm_num)))
    filter_upwards [o, eventually_gt_atTop 0] with L h1 hL
    simp only [id, Real.norm_eq_abs, abs_of_pos hL] at h1 ⊢
    linarith [le_abs_self (C * log L)]
  obtain ⟨L, h1, h3, hL⟩ := ((hC.and ((grow.eventually_gt_atTop M).and (eventually_gt_atTop 0)))).exists
  refine ⟨γ L, 0, L, before le_rfl L, hL, ?_⟩
  have e0 : log (f D (γ L) 0 L (d.x 0)) = log (K.phi (-1) * (1 / L)) + L := by
    rw [ef (before le_rfl L), z0 L hL]
    have e : d.x 0 - γ L = exp (-L) := by simp only [hγ]; ring
    have p : 0 < K.phi (-1) * (1 / L) := mul_pos (exp_pos _) (by positivity)
    rw [e, log_mul p.ne' (by positivity), one_div (exp (-L)), ← exp_neg, neg_neg, log_exp]
  unfold measure Data.measure
  rw [Fin.sum_univ_succ, e0]
  have := mul_le_mul_of_nonneg_right n2 hL.le
  linarith

end Surpyval.OtherMeasuresOffsetNone

#print axioms Surpyval.OtherMeasuresOffsetNone.offset_no_limit
