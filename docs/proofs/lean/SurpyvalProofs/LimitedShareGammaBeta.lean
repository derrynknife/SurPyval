import SurpyvalProofs.LimitedShareGather
import SurpyvalProofs.LimitedShareFamiliesMore

/-!
# Theorem 8: the Gamma and the Beta

Theorem 8 of `docs/proofs/limited_share.rst`. That a Gamma and a Beta can gather at a time comes from their mean and variance (Chebyshev's inequality) and from the density having one hill; the page takes the log-concavity of the chance. Between a member with its mean a little before `t` and one with its mean a little after `t` there is one with half failed by `t`.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.LimitedShareGammaBeta

open LimitedShareOnePeak LimitedShareOwn LimitedShareFamilies LimitedShareFamiliesMore LimitedShareGather

variable {κ M : Type} [Fintype κ] [TopologicalSpace M] {F : ExpFam κ} {S : Set M} {nat : M → κ → ℝ} {inv : (κ → ℝ) → M} {dens : M → ℝ → ℝ}

/-- Members of the mean `μ`, for each `μ` near `t`, with a variance of at most `v`, and a density that is on one side of `t` nowhere above that at `t`. -/
structure Near (F : ExpFam κ) (S : Set M) (dens : M → ℝ → ℝ) (t δ v : ℝ) (way : ℝ → M) : Prop where
  cont : ContinuousOn way (Icc (t - δ) (t + δ))
  mem : ∀ μ ∈ Icc (t - δ) (t + δ), way μ ∈ S
  spread : ∀ μ ∈ Icc (t - δ) (t + δ), IntegrableOn (fun x => (x - μ) ^ 2 * dens (way μ) x) F.X ∧ ∫ x in F.X, (x - μ) ^ 2 * dens (way μ) x ≤ v
  hill : ∀ μ ∈ Icc (t - δ) (t + δ), (∀ x ∈ F.X, x ≤ t → dens (way μ) x ≤ dens (way μ) t) ∨ ∀ x ∈ F.X, t ≤ x → dens (way μ) x ≤ dens (way μ) t

lemma own_int (h : Own F S nat inv dens) {m : M} (hm : m ∈ S) : IntegrableOn (dens m) F.X := by
  by_contra hn
  have := h.total m hm
  rw [integral_undef hn] at this; exact zero_ne_one this

/-- Chebyshev's inequality. -/
lemma far_little (h : Own F S nat inv dens) {m : M} (hm : m ∈ S) {μ v d : ℝ} (hd : 0 < d) (hi : IntegrableOn (fun x => (x - μ) ^ 2 * dens m x) F.X) (hv : ∫ x in F.X, (x - μ) ^ 2 * dens m x ≤ v) {T : Set ℝ} (hT : MeasurableSet T) (far : ∀ x ∈ T, d ^ 2 ≤ (x - μ) ^ 2) : ∫ x in F.X ∩ T, dens m x ≤ v / d ^ 2 := by
  have mX := F.open_X.measurableSet
  have pos : ∀ x ∈ F.X, 0 ≤ dens m x := fun x hx => by rw [dens_eq h hx hm]; exact (mul_pos (exp_pos _) (F.raw_pos _ hx)).le
  rw [le_div_iff₀ (by positivity), mul_comm, ← integral_const_mul]
  refine le_trans ?_ hv
  calc ∫ x in F.X ∩ T, d ^ 2 * dens m x ≤ ∫ x in F.X ∩ T, (x - μ) ^ 2 * dens m x :=
        setIntegral_mono_on (((own_int h hm).mono_set inter_subset_left).const_mul _) (hi.mono_set inter_subset_left) (mX.inter hT) fun x hx => mul_le_mul_of_nonneg_right (far x hx.2) (pos x hx.1)
    _ ≤ ∫ x in F.X, (x - μ) ^ 2 * dens m x :=
        setIntegral_mono_set hi ((ae_restrict_iff' mX).mpr (ae_of_all _ fun x hx => mul_nonneg (sq_nonneg _) (pos x hx))) (ae_of_all _ inter_subset_left)

lemma by_above (h : Own F S nat inv dens) {m : M} (hm : m ∈ S) (c : ℝ) : byAge F dens m c + ∫ x in F.X ∩ Ioi c, dens m x = 1 := by
  have hd := own_int h hm
  have e : F.X = (F.X ∩ Iic c) ∪ (F.X ∩ Ioi c) := by rw [← inter_union_distrib_left, Iic_union_Ioi, inter_univ]
  rw [← h.total m hm]
  conv_rhs => rw [e]
  rw [setIntegral_union ((Iic_disjoint_Ioi le_rfl).mono inter_subset_right inter_subset_right) (F.open_X.measurableSet.inter measurableSet_Ioi) (hd.mono_set inter_subset_left) (hd.mono_set inter_subset_left)]; rfl

/-- A family with members of every mean near `t`, of any small variance, can gather at `t`. -/
lemma gathers_of_near (h : Own F S nat inv dens) (hn : ∀ t ∈ F.X, ∃ δ₀ : ℝ, 0 < δ₀ ∧ ∀ v : ℝ, 0 < v → ∃ way, Near F S dens t δ₀ v way) : Gathers F S dens := by
  intro t ht ε₀ hε₀
  obtain ⟨δ₀, hδ₀, hway⟩ := hn t ht
  -- work with a smaller `ε`
  set ε := min ε₀ 1 / 4 with hε
  have e0 : 0 < min ε₀ 1 := lt_min hε₀ one_pos
  have ε0 : 0 < ε := by positivity
  have ε1 : 4 * ε ≤ ε₀ := by rw [hε]; linarith [min_le_left ε₀ 1]
  have ε2 : 4 * ε ≤ 1 := by rw [hε]; linarith [min_le_right ε₀ 1]
  set η := min (ε / 2) δ₀ with hη
  have η0 : 0 < η := lt_min (by positivity) hδ₀
  have ηδ : η ≤ δ₀ := min_le_right _ _
  have ηε : η ≤ ε / 2 := min_le_left _ _
  have v0 : 0 < ε * η ^ 2 := by positivity
  obtain ⟨way, W⟩ := hway _ v0
  have sub : Icc (t - η) (t + η) ⊆ Icc (t - δ₀) (t + δ₀) := Icc_subset_Icc (by linarith) (by linarith)
  -- Chebyshev: little is at a distance of `η` or more from the mean
  have below : ∀ μ ∈ Icc (t - δ₀) (t + δ₀), ∀ c, c ≤ μ - η → byAge F dens (way μ) c ≤ ε := fun μ hμ c hc => by
    have := far_little h (W.mem μ hμ) η0 (W.spread μ hμ).1 (W.spread μ hμ).2 measurableSet_Iic (T := Iic c) fun x hx => by
      have hx : x ≤ c := hx
      nlinarith
    rwa [mul_div_assoc, div_self (by positivity), mul_one] at this
  have above : ∀ μ ∈ Icc (t - δ₀) (t + δ₀), ∀ c, μ + η ≤ c → 1 - ε ≤ byAge F dens (way μ) c := fun μ hμ c hc => by
    have := far_little h (W.mem μ hμ) η0 (W.spread μ hμ).1 (W.spread μ hμ).2 measurableSet_Ioi (T := Ioi c) fun x hx => by
      have hx : c < x := hx
      nlinarith
    rw [mul_div_assoc, div_self (by positivity), mul_one] at this
    have := by_above h (W.mem μ hμ) c; linarith
  -- between the two a member with half failed by `t`
  obtain ⟨μ, hμ, half⟩ : ∃ μ ∈ Icc (t - η) (t + η), byAge F dens (way μ) t = 1 / 2 := by
    have c : ContinuousOn (fun μ => byAge F dens (way μ) t) (Icc (t - η) (t + η)) := (by_cont h ht).comp (W.cont.mono sub) fun μ hμ => W.mem μ (sub hμ)
    have a1 := above (t - η) (sub ⟨le_rfl, by linarith⟩) t (by linarith)
    have a2 := below (t + η) (sub ⟨by linarith, le_rfl⟩) t (by linarith)
    exact intermediate_value_Icc' (by linarith) c ⟨by linarith, by linarith⟩
  have hm := W.mem μ (sub hμ)
  have mono : ∀ {a b : ℝ}, a ≤ b → byAge F dens (way μ) a ≤ byAge F dens (way μ) b := fun hab => by_mono h hm measurableSet_Iic (inter_subset_inter_right _ (Iic_subset_Iic.mpr hab))
  have lo := below μ (sub hμ) (t - ε) (by linarith [hμ.1])
  have hi := above μ (sub hμ) (t + ε) (by linarith [hμ.2])
  refine ⟨way μ, hm, half, (mono (by linarith)).trans (lo.trans (by linarith)), (by linarith : 1 - ε₀ ≤ 1 - ε).trans (hi.trans (mono (by linarith))), ?_⟩
  -- a quarter fails within `ε` of `t` on either side, where the density is no higher than at `t`
  have hd := own_int h hm
  have pos : ∀ x ∈ F.X, 0 ≤ dens (way μ) x := fun x hx => by rw [dens_eq h hx hm]; exact (mul_pos (exp_pos _) (F.raw_pos _ hx)).le
  have bound : ∀ a b : ℝ, b - a = ε → (∀ x ∈ F.X, x ∈ Ioc a b → dens (way μ) x ≤ dens (way μ) t) → ∫ x in F.X ∩ Ioc a b, dens (way μ) x ≤ ε * dens (way μ) t := fun a b hab hle => by
    have m1 : MeasurableSet (F.X ∩ Ioc a b) := F.open_X.measurableSet.inter measurableSet_Ioc
    have fin : volume (F.X ∩ Ioc a b) ≠ ⊤ := ((measure_mono inter_subset_right).trans_lt measure_Ioc_lt_top).ne
    calc ∫ x in F.X ∩ Ioc a b, dens (way μ) x ≤ ∫ _ in F.X ∩ Ioc a b, dens (way μ) t := setIntegral_mono_on (hd.mono_set inter_subset_left) (integrableOn_const fin) m1 fun x hx => hle x hx.1 hx.2
      _ = volume.real (F.X ∩ Ioc a b) * dens (way μ) t := by rw [setIntegral_const, smul_eq_mul]
      _ ≤ ε * dens (way μ) t := by
        refine mul_le_mul_of_nonneg_right ?_ (pos t ht)
        have := measureReal_mono (μ := volume) (inter_subset_right (s := F.X) (t := Ioc a b)) measure_Ioc_lt_top.ne
        rwa [Real.volume_real_Ioc_of_le (by linarith), hab] at this
  have quarter : 1 / 4 ≤ ε * dens (way μ) t := by
    rcases W.hill μ (sub hμ) with hl | hr
    · have := bound (t - ε) t (by ring) fun x hx hxt => hl x hx hxt.2
      rw [by_sub h hm (by linarith), half] at this; linarith
    · have := bound t (t + ε) (by ring) fun x hx hxt => hr x hx hxt.1.le
      rw [by_sub h hm (by linarith), half] at this; linarith
  rw [div_le_iff₀ hε₀]
  have := mul_le_mul_of_nonneg_right ε1 (pos t ht)
  linarith

/-! ## Mean and variance -/

/-- From the mean and the mean square to the variance. -/
lemma spread_of {X : Set ℝ} {d : ℝ → ℝ} {μ q : ℝ} (h0 : IntegrableOn d X) (e0 : ∫ x in X, d x = 1) (h1 : IntegrableOn (fun x => x * d x) X) (e1 : ∫ x in X, x * d x = μ) (h2 : IntegrableOn (fun x => x ^ 2 * d x) X) (e2 : ∫ x in X, x ^ 2 * d x = q) :
    IntegrableOn (fun x => (x - μ) ^ 2 * d x) X ∧ ∫ x in X, (x - μ) ^ 2 * d x = q - μ ^ 2 := by
  have e : (fun x => (x - μ) ^ 2 * d x) = fun x => x ^ 2 * d x - 2 * μ * (x * d x) + μ ^ 2 * d x := by funext x; ring
  have i1 : IntegrableOn (fun x => x ^ 2 * d x - 2 * μ * (x * d x)) X := h2.sub (h1.const_mul (2 * μ))
  refine ⟨by rw [e]; exact i1.add (h0.const_mul _), ?_⟩
  rw [e, integral_add i1 (h0.const_mul _), integral_sub h2 (h1.const_mul _), integral_const_mul, integral_const_mul, e0, e1, e2]; ring

lemma int_of {X : Set ℝ} {d : ℝ → ℝ} (t : ∫ x in X, d x = 1) : IntegrableOn d X := by
  by_contra hn
  rw [integral_undef hn] at t; exact zero_ne_one t

/-- If `x d(x)` is a number times another density. -/
lemma mean_of {X : Set ℝ} (hX : MeasurableSet X) {f g : ℝ → ℝ} {c : ℝ} (e : ∀ x ∈ X, f x = c * g x) (t : ∫ x in X, g x = 1) : IntegrableOn f X ∧ ∫ x in X, f x = c := by
  have hi : IntegrableOn (fun x => c * g x) X := (int_of t).const_mul c
  exact ⟨hi.congr_fun (fun x hx => (e x hx).symm) hX, by rw [setIntegral_congr_fun hX e, integral_const_mul, t, mul_one]⟩

lemma gamma_up {a r x : ℝ} (ha : 0 < a) (hr : 0 < r) (hx : 0 < x) : x * gammaPDFReal a r x = a / r * gammaPDFReal (a + 1) r x := by
  have := Gamma_pos_of_pos ha
  simp only [gammaPDFReal, hx.le, ite_true]
  rw [Gamma_add_one ha.ne', rpow_add_one hr.ne', add_sub_cancel_right, rpow_sub_one hx.ne']
  field_simp

lemma gamma_spread {a r : ℝ} (ha : 0 < a) (hr : 0 < r) : IntegrableOn (fun x => (x - a / r) ^ 2 * gammaPDFReal a r x) (Ioi 0) ∧ ∫ x in Ioi (0 : ℝ), (x - a / r) ^ 2 * gammaPDFReal a r x = a / r ^ 2 := by
  have t0 := gamma_total ha hr
  obtain ⟨h1, e1⟩ := mean_of measurableSet_Ioi (fun x (hx : x ∈ Ioi (0 : ℝ)) => gamma_up ha hr hx) (gamma_total (by linarith : 0 < a + 1) hr)
  obtain ⟨h2, e2⟩ := mean_of (f := fun x => x ^ 2 * gammaPDFReal a r x) (g := gammaPDFReal (a + 1 + 1) r) (c := a / r * ((a + 1) / r)) measurableSet_Ioi (fun x (hx : x ∈ Ioi (0 : ℝ)) => by
    have k1 := gamma_up ha hr hx
    have k2 := gamma_up (by linarith : 0 < a + 1) hr hx
    linear_combination x * k1 + a / r * k2) (gamma_total (by linarith : 0 < a + 1 + 1) hr)
  obtain ⟨i, e⟩ := spread_of (int_of t0) t0 h1 e1 h2 e2
  exact ⟨i, by rw [e]; field_simp; ring⟩

lemma beta_up {a b x : ℝ} (ha : 0 < a) (hb : 0 < b) (hx : x ∈ Ioo (0 : ℝ) 1) : x * betaPDFReal a b x = a / (a + b) * betaPDFReal (a + 1) b x := by
  have h0 : 0 < x ∧ x < 1 := hx
  have g1 := Gamma_pos_of_pos ha
  have g2 := Gamma_pos_of_pos hb
  have g3 := Gamma_pos_of_pos (add_pos ha hb)
  simp only [betaPDFReal, h0, and_self, ite_true, beta]
  rw [show a + 1 + b = a + b + 1 by ring, Gamma_add_one ha.ne', Gamma_add_one (add_pos ha hb).ne', add_sub_cancel_right, rpow_sub_one h0.1.ne']
  have := add_pos ha hb
  have := h0.1
  field_simp

lemma beta_spread {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : IntegrableOn (fun x => (x - a / (a + b)) ^ 2 * betaPDFReal a b x) (Ioo 0 1) ∧ ∫ x in Ioo (0 : ℝ) 1, (x - a / (a + b)) ^ 2 * betaPDFReal a b x = a / (a + b) * (b / (a + b)) / (a + b + 1) := by
  have t0 := beta_total ha hb
  obtain ⟨h1, e1⟩ := mean_of measurableSet_Ioo (fun x hx => beta_up ha hb hx) (beta_total (by linarith : 0 < a + 1) hb)
  obtain ⟨h2, e2⟩ := mean_of (f := fun x => x ^ 2 * betaPDFReal a b x) (g := betaPDFReal (a + 1 + 1) b) (c := a / (a + b) * ((a + 1) / (a + 1 + b))) measurableSet_Ioo (fun x hx => by
    have k1 := beta_up ha hb hx
    have k2 := beta_up (by linarith : 0 < a + 1) hb hx
    linear_combination x * k1 + a / (a + b) * k2) (beta_total (by linarith : 0 < a + 1 + 1) hb)
  obtain ⟨i, e⟩ := spread_of (int_of t0) t0 h1 e1 h2 e2
  have := add_pos ha hb
  refine ⟨i, by rw [e]; field_simp; ring⟩

/-! ## One hill -/

/-- `log z ≤ log t + (z - t) / t`. -/
lemma log_tangent {z t : ℝ} (hz : 0 < z) (ht : 0 < t) : log z - log t ≤ (z - t) / t := by
  have := log_le_sub_one_of_pos (div_pos hz ht)
  rw [log_div hz.ne' ht.ne'] at this
  rwa [sub_div, div_self ht.ne']

lemma gamma_hill {a r t : ℝ} (ha : 1 ≤ a) (hr : 0 < r) (ht : 0 < t) : (∀ x ∈ Ioi (0 : ℝ), x ≤ t → gammaPDFReal a r x ≤ gammaPDFReal a r t) ∨ ∀ x ∈ Ioi (0 : ℝ), t ≤ x → gammaPDFReal a r x ≤ gammaPDFReal a r t := by
  have hc : 0 < r ^ a / Gamma a := div_pos (rpow_pos_of_pos hr _) (Gamma_pos_of_pos (by linarith))
  have form : ∀ x, 0 < x → gammaPDFReal a r x = r ^ a / Gamma a * exp ((a - 1) * log x - r * x) := fun x hx => by
    simp only [gammaPDFReal, hx.le, ite_true]
    rw [rpow_def_of_pos hx, mul_assoc, ← exp_add]; congr 2; ring
  have key : ∀ x, 0 < x → (x - t) * ((a - 1) / t - r) ≤ 0 → gammaPDFReal a r x ≤ gammaPDFReal a r t := fun x hx h => by
    rw [form x hx, form t ht]
    refine mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) hc.le
    have := mul_le_mul_of_nonneg_left (log_tangent hx ht) (by linarith : 0 ≤ a - 1)
    have e : (a - 1) * ((x - t) / t) = (x - t) * ((a - 1) / t) := by ring
    linarith
  rcases le_total 0 ((a - 1) / t - r) with h | h
  · exact Or.inl fun x hx hxt => key x hx (mul_nonpos_of_nonpos_of_nonneg (by linarith) h)
  · exact Or.inr fun x hx hxt => key x hx (mul_nonpos_of_nonneg_of_nonpos (by linarith) h)

lemma beta_hill {a b t : ℝ} (ha : 1 ≤ a) (hb : 1 ≤ b) (ht : t ∈ Ioo (0 : ℝ) 1) : (∀ x ∈ Ioo (0 : ℝ) 1, x ≤ t → betaPDFReal a b x ≤ betaPDFReal a b t) ∨ ∀ x ∈ Ioo (0 : ℝ) 1, t ≤ x → betaPDFReal a b x ≤ betaPDFReal a b t := by
  have hc : 0 < 1 / beta a b := one_div_pos.mpr (beta_pos (by linarith) (by linarith))
  have form : ∀ x ∈ Ioo (0 : ℝ) 1, betaPDFReal a b x = 1 / beta a b * exp ((a - 1) * log x + (b - 1) * log (1 - x)) := fun x hx => by
    have hx : 0 < x ∧ x < 1 := hx
    simp only [betaPDFReal, hx, and_self, ite_true]
    rw [rpow_def_of_pos hx.1, rpow_def_of_pos (sub_pos.mpr hx.2), mul_assoc, ← exp_add]; congr 2; ring
  have ht0 : 0 < t := ht.1
  have ht1 : 0 < 1 - t := sub_pos.mpr ht.2
  have key : ∀ x ∈ Ioo (0 : ℝ) 1, (x - t) * ((a - 1) / t - (b - 1) / (1 - t)) ≤ 0 → betaPDFReal a b x ≤ betaPDFReal a b t := fun x hx h => by
    rw [form x hx, form t ht]
    refine mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) hc.le
    have h1 := mul_le_mul_of_nonneg_left (log_tangent hx.1 ht0) (by linarith : 0 ≤ a - 1)
    have h2 := mul_le_mul_of_nonneg_left (log_tangent (sub_pos.mpr hx.2) ht1) (by linarith : 0 ≤ b - 1)
    have e : (a - 1) * ((x - t) / t) + (b - 1) * ((1 - x - (1 - t)) / (1 - t)) = (x - t) * ((a - 1) / t - (b - 1) / (1 - t)) := by ring
    linarith
  rcases le_total 0 ((a - 1) / t - (b - 1) / (1 - t)) with h | h
  · exact Or.inl fun x hx hxt => key x hx (mul_nonpos_of_nonpos_of_nonneg (by linarith) h)
  · exact Or.inr fun x hx hxt => key x hx (mul_nonpos_of_nonneg_of_nonpos (by linarith) h)

/-! ## They gather -/

lemma gamma_gathers : Gathers gammaFam quarter fun m => gammaPDFReal m.1 m.2 := by
  refine gathers_of_near limited_share_gamma fun t ht => ?_
  have ht : 0 < t := ht
  refine ⟨t / 2, by positivity, fun v hv => ?_⟩
  set N := max 1 ((2 * t) ^ 2 / v) with hN
  have N1 : 1 ≤ N := le_max_left _ _
  have N2 : (2 * t) ^ 2 / v ≤ N := le_max_right _ _
  have N0 : 0 < N := by linarith
  have mp : ∀ μ ∈ Icc (t - t / 2) (t + t / 2), 0 < μ ∧ μ ≤ 2 * t := fun μ hμ => ⟨by linarith [hμ.1], by linarith [hμ.2]⟩
  refine ⟨fun μ => (N, N / μ), continuousOn_const.prodMk (continuousOn_const.div continuousOn_id fun μ hμ => (mp μ hμ).1.ne'), fun μ hμ => ⟨N0, div_pos N0 (mp μ hμ).1⟩, fun μ hμ => ?_, fun μ hμ => gamma_hill N1 (div_pos N0 (mp μ hμ).1) ht⟩
  obtain ⟨m0, m1⟩ := mp μ hμ
  obtain ⟨i, e⟩ := gamma_spread N0 (div_pos N0 m0)
  have e1 : N / (N / μ) = μ := by field_simp
  rw [e1] at i e
  refine ⟨i, ?_⟩
  change ∫ x in Ioi (0 : ℝ), (x - μ) ^ 2 * gammaPDFReal N (N / μ) x ≤ v
  rw [e, show N / (N / μ) ^ 2 = μ ^ 2 / N by field_simp, div_le_iff₀ N0]
  rw [div_le_iff₀ hv] at N2
  nlinarith

lemma beta_gathers : Gathers betaFam quarter fun m => betaPDFReal m.1 m.2 := by
  refine gathers_of_near limited_share_beta fun t ht => ?_
  have ht0 : 0 < t := ht.1
  have ht1 : 0 < 1 - t := sub_pos.mpr ht.2
  set δ := min t (1 - t) / 2 with hδ
  have mn : 0 < min t (1 - t) := lt_min ht0 ht1
  have δ0 : 0 < δ := by positivity
  have δ1 : 2 * δ ≤ t := by rw [hδ]; linarith [min_le_left t (1 - t)]
  have δ2 : 2 * δ ≤ 1 - t := by rw [hδ]; linarith [min_le_right t (1 - t)]
  refine ⟨δ, δ0, fun v hv => ?_⟩
  set N := max (1 / δ) (1 / v) with hN
  have N1 : 1 / δ ≤ N := le_max_left _ _
  have N2 : 1 / v ≤ N := le_max_right _ _
  have N0 : 0 < N := (one_div_pos.mpr hv).trans_le N2
  rw [div_le_iff₀ δ0] at N1
  rw [div_le_iff₀ hv] at N2
  have mp : ∀ μ ∈ Icc (t - δ) (t + δ), δ ≤ μ ∧ δ ≤ 1 - μ := fun μ hμ => ⟨by linarith [hμ.1], by linarith [hμ.2]⟩
  have big : ∀ x, δ ≤ x → 1 ≤ N * x := fun x hx => N1.trans (mul_le_mul_of_nonneg_left hx N0.le)
  refine ⟨fun μ => (N * μ, N * (1 - μ)), by fun_prop, fun μ hμ => ⟨by linarith [big μ (mp μ hμ).1], by linarith [big _ (mp μ hμ).2]⟩, fun μ hμ => ?_, fun μ hμ => beta_hill (big μ (mp μ hμ).1) (big _ (mp μ hμ).2) ht⟩
  obtain ⟨m0, m1⟩ := mp μ hμ
  obtain ⟨i, e⟩ := beta_spread (by linarith [big μ m0] : 0 < N * μ) (by linarith [big _ m1] : 0 < N * (1 - μ))
  have s : N * μ + N * (1 - μ) = N := by ring
  have e1 : N * μ / N = μ := by field_simp
  have e2 : N * (1 - μ) / N = 1 - μ := by field_simp
  rw [s, e1] at i e
  refine ⟨i, ?_⟩
  change ∫ x in Ioo (0 : ℝ) 1, (x - μ) ^ 2 * betaPDFReal (N * μ) (N * (1 - μ)) x ≤ v
  rw [e, e2, div_le_iff₀ (by linarith)]
  have : μ * (1 - μ) ≤ 1 := by nlinarith
  linarith

/-! ## Theorem 8 -/

lemma quarter_nonempty : quarter.Nonempty := ⟨(1, 1), one_pos, one_pos⟩

/-- Theorem 8 for any family with what it supposes that can gather. -/
lemma share_best_iff (h : Own F S nat inv dens) (hS : S.Nonempty) (hw : WaysOut F S dens) (hg : Gathers F S dens) {D : Data} (hD : D.Legal F.X) (he : ∃ r ∈ D.failed, r.1.Exact) : HasBest F S dens D ↔ ¬∃ t, ∀ r ∈ D.failed, r.1.Explained t := by
  constructor
  · rintro ⟨q, -, hb⟩ ⟨t, ht⟩
    obtain ⟨q', hq', hlt⟩ := limited_share_none_of_gathers h hg hD he ht (allLik F dens D q)
    exact absurd (hb q' hq') (not_le.mpr hlt)
  · intro hn
    refine limited_share_best_of_ways h hS hw hD ?_ hn
    obtain ⟨r, hr, hx⟩ := he
    refine ⟨r, hr, ?_⟩
    cases h : r.1 with
    | «at» x => trivial
    | within l r => rw [h] at hx; exact absurd hx id

/-- **Theorem 8** of limited_share.rst for the Gamma, with an exact failure. Suppose of the family without a limited share that `C` goes to minus infinity on every way out (`WaysOut`). Then there is a highest point exactly when no one time explains every failed row. -/
theorem limited_share_gamma_iff (hw : WaysOut gammaFam quarter fun m => gammaPDFReal m.1 m.2) {D : Data} (hD : D.Legal (Ioi 0)) (he : ∃ r ∈ D.failed, r.1.Exact) :
    HasBest gammaFam quarter (fun m => gammaPDFReal m.1 m.2) D ↔ ¬∃ t, ∀ r ∈ D.failed, r.1.Explained t := share_best_iff limited_share_gamma quarter_nonempty hw gamma_gathers hD he

/-- **Theorem 8** of limited_share.rst for the Gamma, without an exact failure but with a range with both ends inside the support. -/
theorem limited_share_gamma_exists (hw : WaysOut gammaFam quarter fun m => gammaPDFReal m.1 m.2) {D : Data} (hD : D.Legal (Ioi 0)) (h2 : ∃ r ∈ D.failed, r.1.TwoEnded (Ioi 0)) (hn : ¬∃ t, ∀ r ∈ D.failed, r.1.Explained t) :
    HasBest gammaFam quarter (fun m => gammaPDFReal m.1 m.2) D := limited_share_best_of_ways limited_share_gamma quarter_nonempty hw hD h2 hn

/-- **Theorem 8** of limited_share.rst for the Beta, with an exact failure. -/
theorem limited_share_beta_iff (hw : WaysOut betaFam quarter fun m => betaPDFReal m.1 m.2) {D : Data} (hD : D.Legal (Ioo 0 1)) (he : ∃ r ∈ D.failed, r.1.Exact) :
    HasBest betaFam quarter (fun m => betaPDFReal m.1 m.2) D ↔ ¬∃ t, ∀ r ∈ D.failed, r.1.Explained t := share_best_iff limited_share_beta quarter_nonempty hw beta_gathers hD he

/-- **Theorem 8** of limited_share.rst for the Beta, without an exact failure but with a range with both ends inside the support. -/
theorem limited_share_beta_exists (hw : WaysOut betaFam quarter fun m => betaPDFReal m.1 m.2) {D : Data} (hD : D.Legal (Ioo 0 1)) (h2 : ∃ r ∈ D.failed, r.1.TwoEnded (Ioo 0 1)) (hn : ¬∃ t, ∀ r ∈ D.failed, r.1.Explained t) :
    HasBest betaFam quarter (fun m => betaPDFReal m.1 m.2) D := limited_share_best_of_ways limited_share_beta quarter_nonempty hw hD h2 hn

end Surpyval.LimitedShareGammaBeta

#print axioms Surpyval.LimitedShareGammaBeta.limited_share_gamma_iff
#print axioms Surpyval.LimitedShareGammaBeta.limited_share_gamma_exists
#print axioms Surpyval.LimitedShareGammaBeta.limited_share_beta_iff
#print axioms Surpyval.LimitedShareGammaBeta.limited_share_beta_exists
