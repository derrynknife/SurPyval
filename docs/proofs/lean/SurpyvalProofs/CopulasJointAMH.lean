import SurpyvalProofs.CopulasJointFamilies

/-!
# Theorem 14: the AMH, and turned series

`docs/proofs/copulas.rst`, Theorem 14: the AMH has the Clayton's line without the term in `Δ`; and a copula
with both series turned is the same copula on the mirrored law.
-/

open Real Set Filter Topology

namespace Surpyval.CopulasJoint

open FirstPageLaw CopulasRows CopulasFar
open CopulasGauss (Score)
open CopulasAMH (Side cop giv den)

/-- `c ≤ 3 / max (u, v)`. -/
lemma amh_den_le {t u v : ℝ} (ht : t ∈ Icc (-1 : ℝ) 1) (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioo (0 : ℝ) 1) :
    den t u v ≤ 3 / max u v := by
  obtain ⟨t1, t2⟩ := ht
  obtain ⟨u0, u1⟩ := hu
  obtain ⟨v0, v1⟩ := hv
  have a0 : 0 < (1 - u) * (1 - v) := mul_pos (by linarith) (by linarith)
  have a1 : (1 - u) * (1 - v) < 1 := by nlinarith
  have uv0 := mul_pos u0 v0
  set W := 1 - t * (1 - u) * (1 - v) with hW
  have eW : W = 1 - t * ((1 - u) * (1 - v)) := by rw [hW]; ring
  have M0 : 0 < max u v := lt_max_of_lt_left u0
  have M1 : max u v ≤ 1 := max_le u1.le v1.le
  unfold den
  rw [← hW]
  rcases le_total 0 t with t0 | t0
  · have w1 : 1 - t ≤ W := by rw [eW]; nlinarith
    have w2 : u + v - u * v ≤ W := by rw [eW]; nlinarith
    have wm : max u v ≤ W := max_le (by nlinarith) (by nlinarith)
    have W0 : 0 < W := M0.trans_le wm
    have w3 : u * v ≤ W ^ 2 := by
      have := mul_le_mul ((le_max_left u v).trans wm) ((le_max_right u v).trans wm) v0.le W0.le
      rwa [← sq] at this
    have top : (1 - t) * W + 2 * t * (u * v) ≤ 3 * W ^ 2 := by nlinarith [mul_nonneg t0 uv0.le]
    calc ((1 - t) * W + 2 * t * (u * v)) / W ^ 3 ≤ 3 * W ^ 2 / W ^ 3 :=
          div_le_div_of_nonneg_right top (by positivity)
      _ = 3 / W := by field_simp
      _ ≤ _ := div_le_div_of_nonneg_left (by norm_num) M0 wm
  · have W1 : 1 ≤ W := by rw [eW]; nlinarith
    have top : (1 - t) * W + 2 * t * (u * v) ≤ 2 * W ^ 3 := by
      have : W ≤ W ^ 3 := by nlinarith [sq_nonneg W]
      nlinarith [mul_nonneg (neg_nonneg.mpr t0) uv0.le]
    have W0 : 0 < W := by linarith
    calc ((1 - t) * W + 2 * t * (u * v)) / W ^ 3 ≤ 2 := by rw [div_le_iff₀ (by positivity)]; exact top
      _ ≤ 3 / max u v := by rw [le_div_iff₀ M0]; linarith

lemma giv_ends {t u : ℝ} (ht : t ∈ Icc (-1 : ℝ) 1) (hu : u ∈ Ioo (0 : ℝ) 1) {a b : ℝ} (ha : 0 ≤ a) (hab : a < b)
    (hb : b ≤ 1) : giv t u b - giv t u a ≤ 1 := by
  have m := (CopulasAMH.giv_mono ht hu).monotoneOn
  have h0 := m (show (0 : ℝ) ∈ Icc 0 1 by simp) ⟨ha, hab.le.trans hb⟩ ha
  have h1 := m ⟨ha.trans hab.le, hb⟩ (show (1 : ℝ) ∈ Icc 0 1 by simp) hb
  simp only [giv] at h0 h1 ⊢
  norm_num at h0 h1
  linarith

lemma kinds_le_one {t : ℝ} (ht : t ∈ Icc (-1 : ℝ) 1) (K L : Law) {s q : Score} (hs : s.Legal) (hq : q.Legal)
    (h : ¬SeenBoth s q) : CopulasAMH.like t (toSide K s) (toSide L q) ≤ 1 := by
  have hs' := toSide_legal K hs
  have hq' := toSide_legal L hq
  cases s with
  | «at» u => cases q with
    | «at» v => exact absurd trivial h
    | range a b => exact giv_ends ht hs' hq'.1 hq'.2.1 hq'.2.2
  | range a b => cases q with
    | «at» v => exact giv_ends ht hq' hs'.1 hs'.2.1 hs'.2.2
    | range c d =>
      have m := (CopulasAMH.rect_mono ht hq'.1 hq'.2.1 hq'.2.2).monotoneOn
      have h0 := m (show (0 : ℝ) ∈ Icc 0 1 by simp) ⟨hs'.1, hs'.2.1.le.trans hs'.2.2⟩ hs'.1
      have h1 := m ⟨hs'.1.trans hs'.2.1.le, hs'.2.2⟩ (show (1 : ℝ) ∈ Icc 0 1 by simp) hs'.2.2
      simp only [cop] at h0 h1
      norm_num at h0 h1
      have := (Fe_mem L c).1
      have := (Fe_mem L d).2
      simp only [toSide, CopulasAMH.like, cop]
      linarith

lemma amh_le_one {t : ℝ} (ht : t ∈ Icc (-1 : ℝ) 1) (L : Law) {s q : Score} (hs : s.Legal) (hq : q.Legal)
    (h : ¬SeenBoth s q) : CopulasAMH.like t (toSide L s) (toSide L q) ≤ 1 := kinds_le_one ht L L hs hq h

section Moving

variable {ι : Type*} {l : Filter ι}

lemma cop_move {T x y : ι → ℝ} {t a b : ℝ} (ht : t ∈ Icc (-1 : ℝ) 1) (hT : Tendsto T l (𝓝 t)) (ha : Ends l x a)
    (hb : Ends l y b) : Tendsto (fun i => cop (T i) (x i) (y i)) l (𝓝 (cop t a b)) := by
  rcases ha with ⟨rfl, ha⟩ | ⟨ha, -, hat⟩
  · simp only [cop, ha, zero_mul, zero_div]; exact tendsto_const_nhds
  · rcases hb with ⟨rfl, hb⟩ | ⟨hb, -, hbt⟩
    · simp only [cop, hb, mul_zero, zero_div]; exact tendsto_const_nhds
    · exact (hat.mul hbt).div (((hT.mul (hat.const_sub 1)).mul (hbt.const_sub 1)).const_sub 1)
        (CopulasAMH.base_pos ht ⟨ha.1.le, ha.2⟩ ⟨hb.1.le, hb.2⟩ (Or.inl ha.1)).ne'

lemma giv_move {T x y : ι → ℝ} {t u b : ℝ} (ht : t ∈ Icc (-1 : ℝ) 1) (hT : Tendsto T l (𝓝 t))
    (hu : u ∈ Ioo (0 : ℝ) 1) (hx : Tendsto x l (𝓝 u)) (hb : Ends l y b) :
    Tendsto (fun i => giv (T i) (x i) (y i)) l (𝓝 (giv t u b)) := by
  rcases hb with ⟨rfl, hb⟩ | ⟨hb, -, hbt⟩
  · simp only [giv, hb, zero_mul, zero_div]; exact tendsto_const_nhds
  · exact (hbt.mul ((hT.mul (hbt.const_sub 1)).const_sub 1)).div
      ((((hT.mul (hx.const_sub 1)).mul (hbt.const_sub 1)).const_sub 1).pow 2)
      (pow_pos (CopulasAMH.base_pos ht ⟨hu.1.le, hu.2.le⟩ ⟨hb.1.le, hb.2⟩ (Or.inl hu.1)) 2).ne'

lemma den_move {T x y : ι → ℝ} {t u v : ℝ} (ht : t ∈ Icc (-1 : ℝ) 1) (hT : Tendsto T l (𝓝 t))
    (hu : u ∈ Ioo (0 : ℝ) 1) (hx : Tendsto x l (𝓝 u)) (hv : v ∈ Ioo (0 : ℝ) 1) (hy : Tendsto y l (𝓝 v)) :
    Tendsto (fun i => den (T i) (x i) (y i)) l (𝓝 (den t u v)) := by
  have w := ((hT.mul (hx.const_sub 1)).mul (hy.const_sub 1)).const_sub 1
  exact ((((hT.const_sub 1).mul w).add ((hT.const_mul 2).mul (hx.mul hy)))).div (w.pow 3)
    (pow_pos (CopulasAMH.base_pos ht ⟨hu.1.le, hu.2.le⟩ ⟨hv.1.le, hv.2.le⟩ (Or.inl hu.1)) 3).ne'

lemma amh_move {T : ι → ℝ} {t : ℝ} (ht : t ∈ Icc (-1 : ℝ) 1) (hT : Tendsto T l (𝓝 t)) {S Q : ι → Side}
    {s q : Side} (hs : SideMoves l S s) (hq : SideMoves l Q q) :
    Tendsto (fun i => CopulasAMH.like (T i) (S i) (Q i)) l (𝓝 (CopulasAMH.like t s q)) := by
  cases s with
  | seen u =>
    obtain ⟨hu, x, ex, hx⟩ := hs
    cases q with
    | seen v =>
      obtain ⟨hv, y, ey, hy⟩ := hq
      simpa only [ex, ey, CopulasAMH.like] using den_move ht hT hu hx hv hy
    | range c d =>
      obtain ⟨-, a, b, e, ha, hb⟩ := hq
      simpa only [ex, e, CopulasAMH.like] using (giv_move ht hT hu hx hb).sub (giv_move ht hT hu hx ha)
  | range c d =>
    obtain ⟨-, a, b, e, ha, hb⟩ := hs
    cases q with
    | seen v =>
      obtain ⟨hv, y, ey, hy⟩ := hq
      simpa only [ey, e, CopulasAMH.like] using (giv_move ht hT hv hy hb).sub (giv_move ht hT hv hy ha)
    | range c' d' =>
      obtain ⟨-, a', b', e', ha', hb'⟩ := hq
      simpa only [e, e', CopulasAMH.like] using ((cop_move ht hT hb hb').sub (cop_move ht hT ha hb')).sub
        ((cop_move ht hT hb ha').sub (cop_move ht hT ha ha'))

end Moving

/-- The AMH, `-1 ≤ θ ≤ 1`. -/
noncomputable def amhJ {L : Law} (h : Tame L) : Joint L (claytonD L) (claytonE L) where
  Θ := Icc (-1) 1
  far _ := 0
  lik t s q := CopulasAMH.like t (toSide L s) (toSide L q)
  some := ⟨0, by norm_num⟩
  far_nonneg _ _ := le_rfl
  near_compact M := by
    by_cases hM : (0 : ℝ) ≤ M
    · have : {t : ℝ | t ∈ Icc (-1 : ℝ) 1 ∧ (0 : ℝ) ≤ M} = Icc (-1) 1 := by ext t; simp [hM]
      rw [this]; exact isCompact_Icc
    · have : {t : ℝ | t ∈ Icc (-1 : ℝ) 1 ∧ (0 : ℝ) ≤ M} = ∅ := by ext t; simp [hM]
      rw [this]; exact isCompact_empty
  pos t ht s q hs hq := CopulasAMH.like_pos ht (toSide_legal L hs) (toSide_legal L hq)
  le_one t ht s q hs hq h := amh_le_one ht L hs hq h
  cont s q hs hq p hp := by
    obtain ⟨h1, h2, h3⟩ := hp
    have c : ∀ f : Par → ℝ, Continuous f → Tendsto f (𝓝[{p | 0 < p.2.1 ∧ 0 < p.2.2.2.1 ∧
        p.2.2.2.2 ∈ Icc (-1 : ℝ) 1}] p) (𝓝 (f p)) := fun f hf =>
      (hf.tendsto p).mono_left nhdsWithin_le_nhds
    exact amh_move h3 (c (fun p => p.2.2.2.2) (by fun_prop))
      (put_move L (c (fun p => p.1) (by fun_prop)) (c (fun p => p.2.1) (by fun_prop)) h1 hs)
      (put_move L (c (fun p => p.2.2.1) (by fun_prop)) (c (fun p => p.2.2.2.1) (by fun_prop)) h2 hq)
  bound := by
    refine ⟨log 3, 1, one_pos, fun t ht z₁ z₂ => ?_⟩
    have hu := F_mem L z₁
    have hv := F_mem L z₂
    have := log_le_log (CopulasAMH.den_pos ht hu hv) (amh_den_le ht hu hv)
    have M0 : 0 < max (L.F z₁) (L.F z₂) := lt_max_of_lt_left hu.1
    rw [log_div three_ne_zero M0.ne'] at this
    simp only [toSide, CopulasAMH.like, claytonE]
    norm_num
    linarith
  three := (clayton_raw h).three
  apart := ⟨1, one_pos, fun z₁ z₂ => by rw [one_mul]; exact logs_apart (F_mem L _) (F_mem L _)⟩

/-! ## Both series turned -/

lemma std_neg (m s : ℝ) (a : EReal) : std m s (-a) = -std (-m) s a := by
  induction a with
  | bot => rfl
  | top => rfl
  | coe y =>
    rw [← EReal.coe_neg]
    show (((-y - m) / s : ℝ) : EReal) = -(((y - -m) / s : ℝ) : EReal)
    rw [← EReal.coe_neg]; congr 1; ring

lemma put_turn (m s : ℝ) (q : Score) : (put m s q).turn = put (-m) s q.turn := by
  cases q with
  | «at» y => simp only [put, Score.turn]; congr 1; ring
  | range a b => simp only [put, Score.turn, std_neg, neg_neg]

/-- A copula with both series turned, on any law, from the copula on the mirrored one. -/
noncomputable def Joint.turned {L : Law} {d E : ℝ → ℝ → ℝ} (J : Joint L.mirror d E) (raw : Raw L.mirror d E) :
    Joint L (fun z₁ z₂ => d (-z₁) (-z₂)) (fun z₁ z₂ => E (-z₁) (-z₂)) where
  Θ := J.Θ
  far := J.far
  lik t s q := J.lik t s.turn q.turn
  some := J.some
  far_nonneg := J.far_nonneg
  near_compact := J.near_compact
  pos t ht s q hs hq := J.pos t ht _ _ (CopulasGauss.Score.turn_legal hs) (CopulasGauss.Score.turn_legal hq)
  le_one t ht s q hs hq h := J.le_one t ht _ _ (CopulasGauss.Score.turn_legal hs)
    (CopulasGauss.Score.turn_legal hq) (by cases s <;> cases q <;> simp_all [SeenBoth, Score.turn])
  cont s q hs hq := by
    have := (J.cont _ _ (CopulasGauss.Score.turn_legal hs) (CopulasGauss.Score.turn_legal hq)).comp
      (f := fun p : Par => ((-p.1, p.2.1, -p.2.2.1, p.2.2.2.1, p.2.2.2.2) : Par))
      (s := {p | 0 < p.2.1 ∧ 0 < p.2.2.2.1 ∧ p.2.2.2.2 ∈ J.Θ})
      (Continuous.continuousOn (by fun_prop)) fun p hp => hp
    refine this.congr fun p _ => ?_
    simp only [Function.comp, put_turn]
  bound := by
    obtain ⟨C, k, k0, h⟩ := J.bound
    exact ⟨C, k, k0, fun t ht z₁ z₂ => h t ht (-z₁) (-z₂)⟩
  three := (Raw.of_mirror raw).three
  apart := by
    obtain ⟨c, c0, h⟩ := J.apart
    refine ⟨c, c0, fun z₁ z₂ => ?_⟩
    have := h (-z₁) (-z₂)
    rwa [mirror_F, mirror_F, show 1 - L.F z₁ - (1 - L.F z₂) = -(L.F z₁ - L.F z₂) by ring, abs_neg] at this

end Surpyval.CopulasJoint
