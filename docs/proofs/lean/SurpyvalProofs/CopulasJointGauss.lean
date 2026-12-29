import SurpyvalProofs.CopulasJointAMH

/-!
# Theorem 14: the Gaussian copula

`docs/proofs/copulas.rst`, Theorem 14: the Gaussian with `0 ≤ ρ < 1`. A place on the law's scale has a
normal score, and a range of places a range of scores.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.CopulasJoint

open FirstPageLaw
open CopulasGauss CopulasPeaks FirstPageMembers

local notation "spr" => CopulasGauss.spread

/-- The normal score of an end. -/
noncomputable def endScore (L : Law) : EReal → EReal
  | ⊥ => ⊥
  | ⊤ => ⊤
  | (z : ℝ) => (nscore L z : EReal)

/-- From places on the scale of the law to normal scores. -/
noncomputable def toScore (L : Law) : Score → Score
  | .at z => .at (nscore L z)
  | .range a b => .range (endScore L a) (endScore L b)

lemma endScore_mono (L : Law) : StrictMono (endScore L) := by
  intro a b h
  induction a with
  | bot => induction b with
    | bot => exact absurd h (lt_irrefl _)
    | top => exact bot_lt_top
    | coe y => exact EReal.bot_lt_coe _
  | top => exact absurd h not_top_lt
  | coe x => induction b with
    | bot => exact absurd h not_lt_bot
    | top => exact EReal.coe_lt_top _
    | coe y => exact EReal.coe_lt_coe_iff.mpr (nscore_mono L (EReal.coe_lt_coe_iff.mp h))

lemma toScore_legal (L : Law) {s : Score} (h : s.Legal) : (toScore L s).Legal := by
  cases s with
  | «at» z => trivial
  | range a b => exact endScore_mono L h

section Moving

variable {ι : Type*} {l : Filter ι}

/-- An end that moves: infinite throughout, or finite with a limit. -/
def EndMoves (l : Filter ι) (x : ι → EReal) (w : EReal) : Prop :=
  (w = ⊥ ∧ ∀ i, x i = ⊥) ∨ (w = ⊤ ∧ ∀ i, x i = ⊤) ∨
    ∃ (f : ι → ℝ) (y : ℝ), w = y ∧ (∀ i, x i = f i) ∧ Tendsto f l (𝓝 y)

def ScoreMoves (l : Filter ι) (S : ι → Score) : Score → Prop
  | .at u => ∃ x : ι → ℝ, (∀ i, S i = .at (x i)) ∧ Tendsto x l (𝓝 u)
  | .range a b => ∃ x y : ι → EReal, (∀ i, S i = .range (x i) (y i)) ∧ EndMoves l x a ∧ EndMoves l y b

lemma cond_move {r x : ι → ℝ} {a b : ι → EReal} {r₀ x₀ : ℝ} {a₀ b₀ : EReal} (h0 : r₀ ∈ Ioo (-1 : ℝ) 1)
    (hr : Tendsto r l (𝓝 r₀)) (hx : Tendsto x l (𝓝 x₀)) (ha : EndMoves l a a₀) (hb : EndMoves l b b₀) :
    Tendsto (fun i => cond (r i) (x i) (a i) (b i)) l (𝓝 (cond r₀ x₀ a₀ b₀)) := by
  have sp : Tendsto (fun i => spr (r i)) l (𝓝 (spr r₀)) := (spread_cont (r := r₀)).tendsto.comp hr
  have one : ∀ (a : ι → EReal) (a₀ : EReal), EndMoves l a a₀ →
      Tendsto (fun i => areaE (std (r i * x i) (spr (r i)) (a i))) l
        (𝓝 (areaE (std (r₀ * x₀) (spr r₀) a₀))) := by
    rintro a a₀ (⟨rfl, h⟩ | ⟨rfl, h⟩ | ⟨f, y, rfl, h, hf⟩)
    · simp only [h, std_bot]; exact tendsto_const_nhds
    · simp only [h, std_top]; exact tendsto_const_nhds
    · simp only [h]
      have c : Continuous area := continuous_iff_continuousAt.mpr fun w => (hasDeriv_area w).continuousAt
      exact (c.tendsto _).comp ((hf.sub (hr.mul hx)).div sp (CopulasGauss.spread_pos h0).ne')
  exact ((one b b₀ hb).sub (one a a₀ ha)).div_const _

lemma inside_move {a b : ι → EReal} {a₀ b₀ : EReal} (ha : EndMoves l a a₀) (hb : EndMoves l b b₀) {x : ℝ}
    (xa : (x : EReal) ≠ a₀) (xb : (x : EReal) ≠ b₀) :
    Tendsto (fun i => inside (a i) (b i) x) l (𝓝 (inside a₀ b₀ x)) := by
  have low : ∀ᶠ i in l, (a i < x ↔ a₀ < x) := by
    rcases ha with ⟨rfl, h⟩ | ⟨rfl, h⟩ | ⟨f, y, rfl, h, hf⟩
    · exact Eventually.of_forall fun i => by rw [h]
    · exact Eventually.of_forall fun i => by rw [h]
    · have xy : x ≠ y := fun e => xa (by rw [e])
      rcases lt_or_gt_of_ne xy with k | k
      · filter_upwards [hf.eventually_const_lt k] with i m
        rw [h, EReal.coe_lt_coe_iff, EReal.coe_lt_coe_iff]
        exact ⟨fun n => absurd n (not_lt.mpr m.le), fun n => absurd n (not_lt.mpr k.le)⟩
      · filter_upwards [hf.eventually_lt_const k] with i m
        rw [h, EReal.coe_lt_coe_iff, EReal.coe_lt_coe_iff]
        exact ⟨fun _ => k, fun _ => m⟩
  have high : ∀ᶠ i in l, ((x : EReal) < b i ↔ (x : EReal) < b₀) := by
    rcases hb with ⟨rfl, h⟩ | ⟨rfl, h⟩ | ⟨f, y, rfl, h, hf⟩
    · exact Eventually.of_forall fun i => by rw [h]
    · exact Eventually.of_forall fun i => by rw [h]
    · have xy : x ≠ y := fun e => xb (by rw [e])
      rcases lt_or_gt_of_ne xy with k | k
      · filter_upwards [hf.eventually_const_lt k] with i m
        rw [h, EReal.coe_lt_coe_iff, EReal.coe_lt_coe_iff]
        exact ⟨fun _ => k, fun _ => m⟩
      · filter_upwards [hf.eventually_lt_const k] with i m
        rw [h, EReal.coe_lt_coe_iff, EReal.coe_lt_coe_iff]
        exact ⟨fun n => absurd n (not_lt.mpr m.le), fun n => absurd n (not_lt.mpr k.le)⟩
  refine tendsto_const_nhds.congr' ?_
  filter_upwards [low, high] with i p q
  simp only [inside, p, q]

lemma ne_almost (a : EReal) : ∀ᵐ x : ℝ, (x : EReal) ≠ a := by
  induction a with
  | bot => exact ae_of_all _ fun x => EReal.coe_ne_bot x
  | top => exact ae_of_all _ fun x => EReal.coe_ne_top x
  | coe y =>
    have : ∀ᵐ x : ℝ, x ≠ y := by simp [ae_iff, measure_singleton]
    filter_upwards [this] with x hx using fun e => hx (EReal.coe_injective e)

/-- The Gaussian's row, all of it moving. -/
theorem gauss_move [l.IsCountablyGenerated] {r : ι → ℝ} {r₀ : ℝ} (h0 : r₀ ∈ Ioo (-1 : ℝ) 1)
    (hr : Tendsto r l (𝓝 r₀)) {S Q : ι → Score} {s q : Score} (hs : ScoreMoves l S s)
    (hq : ScoreMoves l Q q) (lq : ∀ᶠ i in l, (Q i).Legal) :
    Tendsto (fun i => like (r i) (S i) (Q i)) l (𝓝 (like r₀ s q)) := by
  cases s with
  | «at» u =>
    obtain ⟨x, ex, hx⟩ := hs
    cases q with
    | «at» v =>
      obtain ⟨y, ey, hy⟩ := hq
      have p := one_sub_pos h0
      simp only [ex, ey, like, gauss]
      have c1 : Tendsto (fun i => 1 - r i ^ 2) l (𝓝 (1 - r₀ ^ 2)) := (hr.pow 2).const_sub 1
      have c2 : Tendsto (fun i => -(r i ^ 2 * (x i ^ 2 + y i ^ 2) - 2 * r i * x i * y i)) l
          (𝓝 (-(r₀ ^ 2 * (u ^ 2 + v ^ 2) - 2 * r₀ * u * v))) :=
        (((hr.pow 2).mul ((hx.pow 2).add (hy.pow 2))).sub (((hr.const_mul 2).mul hx).mul hy)).neg
      exact (c1.rpow_const (Or.inl p.ne')).mul
        ((c2.div (c1.const_mul 2) (mul_ne_zero two_ne_zero p.ne')).rexp)
    | range c d =>
      obtain ⟨a, b, e, ha, hb⟩ := hq
      simpa only [ex, e, like] using cond_move h0 hr hx ha hb
  | range c d =>
    obtain ⟨a, b, e, ha, hb⟩ := hs
    cases q with
    | «at» v =>
      obtain ⟨y, ey, hy⟩ := hq
      simpa only [ey, e, like] using cond_move h0 hr hy ha hb
    | range c' d' =>
      obtain ⟨a', b', e', ha', hb'⟩ := hq
      simp only [e, e', like]
      have rin : ∀ᶠ i in l, r i ∈ Ioo (-1 : ℝ) 1 := hr.eventually (isOpen_Ioo.mem_nhds h0)
      refine Tendsto.div_const (tendsto_integral_filter_of_dominated_convergence bell ?_ ?_ ?_ ?_) _
      · filter_upwards [rin] with i m using under_measurable m _ _ _ _
      · filter_upwards [rin, lq] with i m n
        rw [e'] at n
        exact ae_of_all _ (under_le m _ _ _ _ n)
      · exact integrable_bell
      · filter_upwards [ne_almost c, ne_almost d] with x xa xb
        exact ((inside_move ha hb xa xb).mul tendsto_const_nhds).mul
          (cond_move h0 hr tendsto_const_nhds ha' hb')

lemma put_score_move (L : Law) {m s : ι → ℝ} {m₀ s₀ : ℝ} (hm : Tendsto m l (𝓝 m₀))
    (hs : Tendsto s l (𝓝 s₀)) (s0 : 0 < s₀) (q : Score) :
    ScoreMoves l (fun i => toScore L (put (m i) (s i) q)) (toScore L (put m₀ s₀ q)) := by
  have pl : ∀ y : ℝ, Tendsto (fun i => nscore L ((y - m i) / s i)) l (𝓝 (nscore L ((y - m₀) / s₀))) :=
    fun y => ((nscore_cont L).tendsto _).comp ((tendsto_const_nhds.sub hm).div hs s0.ne')
  have ends : ∀ a : EReal, EndMoves l (fun i => endScore L (std (m i) (s i) a)) (endScore L (std m₀ s₀ a)) := by
    intro a
    induction a with
    | bot => exact Or.inl ⟨rfl, fun _ => rfl⟩
    | top => exact Or.inr (Or.inl ⟨rfl, fun _ => rfl⟩)
    | coe y => exact Or.inr (Or.inr ⟨_, _, rfl, fun _ => rfl, pl y⟩)
  cases q with
  | «at» y => exact ⟨_, fun _ => rfl, pl y⟩
  | range a b => exact ⟨_, _, fun _ => rfl, ends a, ends b⟩

end Moving

/-- Step 2 for the Gaussian: `1 + far = 1 / √(1 - ρ²)`. -/
lemma gauss_step_two {r : ℝ} (hr : r ∈ Ico (0 : ℝ) 1) (a b : ℝ) :
    log (gauss r a b) ≤ 1 / 2 + log (1 + ((spr r)⁻¹ - 1)) - 1 * ((spr r)⁻¹ - 1) * |a - b|
      + (a ^ 2 + b ^ 2) / 4 := by
  have hr' : r ∈ Ioo (-1 : ℝ) 1 := ⟨by linarith [hr.1], hr.2⟩
  have s0 := CopulasGauss.spread_pos hr'
  have sq' := CopulasGauss.spread_sq hr'
  have s1 : spr r ≤ 1 := by nlinarith [sq_nonneg r]
  rw [gauss_formula hr', ← sq', log_pow]
  have e : 1 + ((spr r)⁻¹ - 1) = (spr r)⁻¹ := by ring
  rw [e, log_inv, ← sq_abs (a - b)]
  set s := spr r
  set D := |a - b| with hD
  have D0 : 0 ≤ D := abs_nonneg _
  have p1 : r * (a ^ 2 + b ^ 2) / (2 * (1 + r)) ≤ (a ^ 2 + b ^ 2) / 4 := by
    rw [div_le_div_iff₀ (by linarith [hr.1]) (by norm_num)]
    have := mul_nonneg (add_nonneg (sq_nonneg a) (sq_nonneg b)) (sub_nonneg.mpr hr.2.le)
    nlinarith
  have p2 : s⁻¹ - 1 ≤ r * s⁻¹ := by
    have : 1 - s ≤ r := by nlinarith [hr.1, hr.2]
    have := mul_le_mul_of_nonneg_right this (inv_pos.mpr s0).le
    rwa [sub_mul, one_mul, mul_inv_cancel₀ s0.ne'] at this
  have p3 := mul_le_mul_of_nonneg_right p2 D0
  have p4 : r * D ^ 2 / (2 * s ^ 2) = r / 2 * (D * s⁻¹) ^ 2 := by field_simp
  rw [p4]
  have p5 := mul_nonneg hr.1 (sq_nonneg (D * s⁻¹ - 1))
  push_cast
  nlinarith [hr.2]

lemma normal_lip : ∃ A > 0, ∀ x y, |normal.F x - normal.F y| ≤ A * |x - y| := by
  obtain ⟨A, B, A0, B0, h⟩ := normal.density_tails
  have b : ∀ w, normal.φ w ≤ A := fun w => (h w).trans (by
    have : exp (-B * |w|) ≤ 1 := exp_le_one_iff.mpr (by nlinarith [abs_nonneg w])
    nlinarith)
  have one : ∀ x y, x < y → normal.F y - normal.F x ≤ A * (y - x) := by
    intro x y hxy
    obtain ⟨z, -, eq⟩ := exists_hasDerivAt_eq_slope normal.F normal.φ hxy normal.continuous_F.continuousOn
      fun u _ => normal.hasDeriv_F u
    rw [eq_div_iff (by linarith)] at eq
    rw [← eq]; exact mul_le_mul_of_nonneg_right (b z) (by linarith)
  refine ⟨A, A0, fun x y => ?_⟩
  rcases lt_trichotomy x y with h | h | h
  · rw [abs_sub_comm, abs_of_pos (sub_pos.mpr (normal.F_mono h)), abs_sub_comm, abs_of_pos (by linarith)]
    exact one x y h
  · rw [h]; simp
  · rw [abs_of_pos (sub_pos.mpr (normal.F_mono h)), abs_of_pos (by linarith)]
    exact one y x h

/-- The Gaussian, `0 ≤ ρ < 1`. -/
noncomputable def gaussJ {L : Law} (h : Tame L) : Joint L (gaussD L) (gaussE L) where
  Θ := Ico 0 1
  far r := (spr r)⁻¹ - 1
  lik r s q := like r (toScore L s) (toScore L q)
  some := ⟨0, by norm_num⟩
  far_nonneg r hr := by
    have hr' : r ∈ Ioo (-1 : ℝ) 1 := ⟨by linarith [hr.1], hr.2⟩
    have s0 := CopulasGauss.spread_pos hr'
    have : spr r ≤ 1 := by nlinarith [sq_nonneg r, CopulasGauss.spread_sq hr']
    exact sub_nonneg.mpr ((one_le_inv₀ s0).mpr this)
  near_compact M := by
    have e : {r | r ∈ Ico (0 : ℝ) 1 ∧ (spr r)⁻¹ - 1 ≤ M}
        = Icc 0 1 ∩ {r | 1 ≤ (1 + M) * spr r} := by
      ext r
      simp only [mem_ofPred_eq, mem_Ico, mem_inter_iff, mem_Icc]
      constructor
      · rintro ⟨⟨a, b⟩, c⟩
        have s0 := CopulasGauss.spread_pos (r := r) ⟨by linarith, b⟩
        refine ⟨⟨a, b.le⟩, ?_⟩
        have := mul_le_mul_of_nonneg_right (show (spr r)⁻¹ ≤ 1 + M by linarith) s0.le
        rwa [inv_mul_cancel₀ s0.ne'] at this
      · rintro ⟨⟨a, b⟩, c⟩
        have b' : r < 1 := by
          rcases b.lt_or_eq with b | b
          · exact b
          · rw [b] at c; norm_num [CopulasGauss.spread] at c
        have s0 := CopulasGauss.spread_pos (r := r) ⟨by linarith, b'⟩
        refine ⟨⟨a, b'⟩, ?_⟩
        have := mul_le_mul_of_nonneg_right c (inv_pos.mpr s0).le
        rw [mul_assoc, mul_inv_cancel₀ s0.ne'] at this
        linarith
    rw [e]
    refine isCompact_Icc.inter_right (isClosed_le continuous_const (continuous_const.mul ?_))
    fun_prop
  pos r hr s q hs hq := like_pos ⟨by linarith [hr.1], hr.2⟩ (toScore_legal L hs) (toScore_legal L hq)
  le_one r hr s q hs hq h := CopulasCovariates.gauss_le_one ⟨by linarith [hr.1], hr.2⟩ (toScore_legal L hs)
    (toScore_legal L hq) (by cases s <;> cases q <;> simp_all [SeenBoth, toScore, CopulasCovariates.BothSeen])
  cont s q hs hq p hp := by
    obtain ⟨h1, h2, h3⟩ := hp
    set D : Set Par := {p | 0 < p.2.1 ∧ 0 < p.2.2.2.1 ∧ p.2.2.2.2 ∈ Ico (0 : ℝ) 1}
    have c : ∀ f : Par → ℝ, Continuous f → Tendsto f (𝓝[D] p) (𝓝 (f p)) := fun f hf =>
      (hf.tendsto p).mono_left nhdsWithin_le_nhds
    refine gauss_move ⟨by linarith [h3.1], h3.2⟩ (c (fun p => p.2.2.2.2) (by fun_prop))
      (put_score_move L (c (fun p => p.1) (by fun_prop)) (c (fun p => p.2.1) (by fun_prop)) h1 s)
      (put_score_move L (c (fun p => p.2.2.1) (by fun_prop)) (c (fun p => p.2.2.2.1) (by fun_prop)) h2 q) ?_
    filter_upwards [self_mem_nhdsWithin] with p hp using toScore_legal L (put_legal hp.2.1 hq)
  bound := ⟨1 / 2, 1, one_pos, fun r hr z₁ z₂ => gauss_step_two hr _ _⟩
  three := (gauss_raw h).three
  apart := by
    obtain ⟨A, A0, hA⟩ := normal_lip
    refine ⟨A⁻¹, inv_pos.mpr A0, fun z₁ z₂ => ?_⟩
    have := hA (nscore L z₁) (nscore L z₂)
    rw [nscore_spec, nscore_spec] at this
    rw [inv_mul_le_iff₀ A0]; exact this

end Surpyval.CopulasJoint
