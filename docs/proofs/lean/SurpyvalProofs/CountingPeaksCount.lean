import SurpyvalProofs.CountingPeaksWeibull
import SurpyvalProofs.GeneralBest
import SurpyvalProofs.SolvedGompertzStrips

/-!
# The count of the peaks of a Gompertz and of a Weibull, by steps

**Theorem 5** of `docs/proofs/counting_peaks.rst` for failures and running units through windows, with the ends of Theorem 4:

* `gompertz_count`: a Gompertz;
* `weibull_count`: a Weibull with a unit watched from the start (the lower end by (b) or by (c));
* `weibull_late_count`: a Weibull whose units all entered late: the count begins at `b = 0`, on the log of the age.

The steps are cut from `e 0 = b₀` to `e n = b₁`, each of one of the page's three kinds.
-/

open Real Set Filter Topology

namespace Surpyval.CountingPeaksCount

open CountingPeaksWatched CountingPeaksWindows CountingPeaksSteps CountingPeaksEnds CountingPeaksUnits CountingPeaksWeibull SolvedGompertzStrips

/-- The steps of the third kind on which the slope of the ridge falls through 0. -/
def Falling {ι : Type*} [Fintype ι] (W : Watched ι) (e : ℕ → ℝ) (n : ℕ) : Set ℕ := {i | i < n ∧ OneWayStep W (e i) (e (i + 1)) ∧ 0 < gg W (e i) ∧ gg W (e (i + 1)) < 0}
/-- And those on which it rises. -/
def Rising {ι : Type*} [Fintype ι] (W : Watched ι) (e : ℕ → ℝ) (n : ℕ) : Set ℕ := {i | i < n ∧ OneWayStep W (e i) (e (i + 1)) ∧ gg W (e i) < 0 ∧ 0 < gg W (e (i + 1))}
/-- Each step is of one of the page's three kinds. -/
def Kinds {ι : Type*} [Fintype ι] (W : Watched ι) (e : ℕ → ℝ) (n : ℕ) : Prop := ∀ i < n, NoMember W (e i) (e (i + 1)) ∨ NoZero W (e i) (e (i + 1)) ∨ OneWayStep W (e i) (e (i + 1))

/-- What Theorem 5 says of the peaks of `f` on the members `P`, with the units `W`: how many, no other tops, and how many points with both slopes 0 that are none. -/
def Counted {ι : Type*} [Fintype ι] (W : Watched ι) (e : ℕ → ℝ) (n : ℕ) (f : ℝ × ℝ → ℝ) (P : Set (ℝ × ℝ)) : Prop :=
  {q | IsPeakOf f P q}.encard = (Falling W e n).encard ∧ (∀ q, IsTopOf f P q → IsPeakOf f P q) ∧
    {q | (q ∈ P ∧ HasDerivAt (fun b => f (b, q.2)) 0 q.1 ∧ HasDerivAt (fun θ => f (q.1, θ)) 0 q.2) ∧ ¬IsPeakOf f P q}.encard = (Rising W e n).encard

variable {ι : Type*} [Fintype ι] {W : Watched ι} {S : Set ℝ} {e : ℕ → ℝ} {n : ℕ}

lemma zero_best (h : Good W) {b : ℝ} (z : Zero W S b) : IsBestRate W b (cc W b / W.A b) ∧ W.g b (cc W b / W.A b * W.A b) = 0 := by
  have p := A_pos h z.2.1.1
  exact ⟨(best_rate_iff h z.2.1.1).mpr ⟨z.2.1, z.2.2.1, rfl⟩, by rw [div_mul_cancel₀ _ p.ne']; exact z.2.2.2⟩

/-- Theorem 5 with the two ends of Theorem 4, for a function that is the likelihood of the units but for a number. -/
theorem counted (h : Good W) (cB : Convex ℝ W.B) (oS : IsOpen S) (hS : S ⊆ W.B) (hn : 0 < n) (order : ∀ i < n, e i < e (i + 1)) (inS : Ioo (e 0) (e n) ⊆ S) (kinds : Kinds W e n)
    (low : ∀ b, Zero W S b → e 0 ≤ b) (topB : e n ∈ W.B) (top : W.lowSum (e n) < 0) {f : ℝ × ℝ → ℝ} {K : ℝ} (hf : ∀ b ∈ S, ∀ θ, 0 < θ → f (b, θ) = W.lik b θ - K) : Counted W e n f (S ×ˢ Ioi 0) := by
  have ends : ∀ b, Zero W S b → e 0 ≤ b ∧ b ≤ e n := fun b z => ⟨low b z, by
    by_contra hc
    obtain ⟨b1, b2⟩ := zero_best h z
    have := slope_below h cB topB top z.2.1.1 (not_le.mp hc).le b1
    linarith⟩
  obtain ⟨c1, c2, c3⟩ := peaks_by_steps h hn order oS hS inS ends kinds
  have eq : EqOn f (fun q => onPairs W q - K) (S ×ˢ Ioi 0) := fun q hq => hf q.1 hq.1 q.2 hq.2
  have pk : ∀ q, IsPeakOf f (S ×ˢ Ioi 0) q ↔ IsPeakOf (onPairs W) (S ×ˢ Ioi 0) q := fun q => by
    constructor
    · rintro ⟨m, ev⟩; exact ⟨m, ev.mono fun y hy my hne => by have := hy my hne; rw [eq my, eq m] at this; simp only at this; linarith⟩
    · rintro ⟨m, ev⟩; exact ⟨m, ev.mono fun y hy my hne => by have := hy my hne; rw [eq my, eq m]; simp only; linarith⟩
  have tp : ∀ q, IsTopOf f (S ×ˢ Ioi 0) q → IsTopOf (onPairs W) (S ×ˢ Ioi 0) q := fun q => by
    rintro ⟨m, ev⟩; exact ⟨m, ev.mono fun y hy my => by have := hy my; rw [eq my, eq m] at this; simp only at this; linarith⟩
  have fl : ∀ q, (q ∈ S ×ˢ Ioi 0 ∧ HasDerivAt (fun b => f (b, q.2)) 0 q.1 ∧ HasDerivAt (fun θ => f (q.1, θ)) 0 q.2) ↔ Flat W S q := fun q => by
    unfold Flat
    refine and_congr_right fun m => ?_
    have n1 : (fun b => f (b, q.2)) =ᶠ[𝓝 q.1] fun b => W.lik b q.2 - K := by filter_upwards [oS.mem_nhds m.1] with b hb using hf b hb _ m.2
    have n2 : (fun θ => f (q.1, θ)) =ᶠ[𝓝 q.2] fun θ => W.lik q.1 θ - K := by filter_upwards [Ioi_mem_nhds (show (0:ℝ) < q.2 from m.2)] with θ hθ using hf _ m.1 _ hθ
    rw [n1.hasDerivAt_iff, n2.hasDerivAt_iff, hasDerivAt_sub_const_iff, hasDerivAt_sub_const_iff]
  refine ⟨?_, fun q ht => (pk q).mpr (c2 q (tp q ht)), ?_⟩
  · simp only [pk]; exact c1
  · simp only [pk, fl]; exact c3

/-- **Theorem 5** of counting_peaks.rst for a Gompertz: with the ends `b₀ = e 0` and `b₁ = e n` of Theorem 4 (b), the likelihood has as many peaks as there are steps of the third kind with `g > 0` at the left end and `g < 0` at the right, no other tops, and as
many other points with both slopes 0 as there are steps with the signs the other way round. -/
theorem gompertz_count {D : ι → Row} (h : ∀ i, (D i).Through) (hf : ∃ i x, (D i).seen = .failedAt x) (hn : 0 < n) (order : ∀ i < n, e i < e (i + 1)) (kinds : Kinds (gompUnits D) e n) (low : 0 < (gompUnits D).highSum (e 0)) (top : (gompUnits D).lowSum (e n) < 0) :
    Counted (gompUnits D) e n (fun q => gompLikOf D q.1 q.2) (univ ×ˢ Ioi 0) := by
  have g := gomp_good h hf
  refine counted g convex_univ isOpen_univ (subset_univ _) hn order (subset_univ _) kinds (fun b z => ?_) (mem_univ _) top (K := 0) fun b _ θ hθ => by rw [sub_zero]; exact gomp_lik h hθ
  by_contra hc
  obtain ⟨b1, b2⟩ := zero_best g z
  have := slope_above g convex_univ (mem_univ _) low (mem_univ b) (not_le.mp hc).le b1
  linarith

/-! ## The Weibull -/

/-- The scale and the shape against the shape `b` and the `θ` of the hazard `θ t ^ (b - 1)`. -/
noncomputable def toRates : OpenPartialHomeomorph (ℝ × ℝ) (ℝ × ℝ) where
  toFun q := (q.2, q.2 * q.1 ^ (-q.2))
  invFun p := (scaleAt p.1 (p.2 / p.1), p.1)
  source := Ioi 0 ×ˢ Ioi 0
  target := Ioi 0 ×ˢ Ioi 0
  map_source' := fun q hq => ⟨hq.2, mul_pos hq.2 (rpow_pos_of_pos hq.1 _)⟩
  map_target' := fun p hp => ⟨rpow_pos_of_pos (div_pos hp.2 hp.1) _, hp.1⟩
  left_inv' := fun q hq => by
    have h2 : q.2 ≠ 0 := ne_of_gt hq.2
    refine Prod.ext ?_ rfl
    show scaleAt q.2 (q.2 * q.1 ^ (-q.2) / q.2) = q.1
    rw [mul_div_cancel_left₀ _ h2]; exact scaleAt_rate hq.1 hq.2
  right_inv' := fun p hp => by
    have h1 : p.1 ≠ 0 := ne_of_gt hp.1
    refine Prod.ext rfl ?_
    show p.1 * scaleAt p.1 (p.2 / p.1) ^ (-p.1) = p.2
    rw [rate_scaleAt hp.1 (div_pos hp.2 hp.1), mul_div_cancel₀ _ h1]
  open_source := isOpen_Ioi.prod isOpen_Ioi
  open_target := isOpen_Ioi.prod isOpen_Ioi
  continuousOn_toFun := fun q hq => (continuousAt_snd.prodMk (continuousAt_snd.mul (continuousAt_fst.rpow continuousAt_snd.neg (Or.inl (ne_of_gt hq.1))))).continuousWithinAt
  continuousOn_invFun := fun p hp => by
    have h1 : p.1 ≠ 0 := ne_of_gt hp.1
    have h2 : p.2 / p.1 ≠ 0 := (div_pos hp.2 hp.1).ne'
    exact (((continuousAt_snd.div continuousAt_fst h1).rpow (continuousAt_const.div continuousAt_fst h1) (Or.inl h2)).prodMk continuousAt_fst).continuousWithinAt

/-- The rows as a list, as `Definitions.lean` has them. -/
noncomputable def rowsOf (D : ι → Row) : List Row := Finset.univ.toList.map D

lemma lik_rates (D : ι → Row) {q : ℝ × ℝ} (hq : q ∈ Ioi (0:ℝ) ×ˢ Ioi (0:ℝ)) : (fun p : ℝ × ℝ => weibLikOf D p.1 p.2) (toRates q) = logLik (rowsOf D) q.1 q.2 := by
  have h2 : q.2 ≠ 0 := ne_of_gt hq.2
  show logLik (rowsOf D) (scaleAt q.2 (q.2 * q.1 ^ (-q.2) / q.2)) q.2 = _
  rw [mul_div_cancel_left₀ _ h2, scaleAt_rate hq.1 hq.2]

/-- The peaks in the scale and the shape are those in the shape and the rate. -/
lemma peak_rates (D : ι → Row) {q : ℝ × ℝ} (hq : q ∈ Ioi (0:ℝ) ×ˢ Ioi (0:ℝ)) : IsPeak (rowsOf D) q.1 q.2 ↔ IsPeakOf (fun p : ℝ × ℝ => weibLikOf D p.1 p.2) (Ioi 0 ×ˢ Ioi 0) (toRates q) := by
  have o : ∀ᶠ y in 𝓝 q, y ∈ Ioi (0:ℝ) ×ˢ Ioi (0:ℝ) := (isOpen_Ioi.prod isOpen_Ioi).mem_nhds hq
  refine Iff.trans ?_ (GeneralBest.isPeakOf_comp toRates hq)
  constructor
  · rintro ⟨-, -, ev⟩
    refine ⟨hq, ev.mono fun y hy my hne => ?_⟩
    show (fun p : ℝ × ℝ => weibLikOf D p.1 p.2) (toRates y) < (fun p : ℝ × ℝ => weibLikOf D p.1 p.2) (toRates q)
    rw [lik_rates D my, lik_rates D hq]; exact hy hne
  · rintro ⟨-, ev⟩
    refine ⟨hq.1, hq.2, ?_⟩
    filter_upwards [ev, o] with y hy my hne
    have h := hy my hne
    have h : (fun p : ℝ × ℝ => weibLikOf D p.1 p.2) (toRates y) < (fun p : ℝ × ℝ => weibLikOf D p.1 p.2) (toRates q) := h
    rwa [lik_rates D my, lik_rates D hq] at h

lemma top_rates (D : ι → Row) {q : ℝ × ℝ} (ht : IsTop (rowsOf D) q.1 q.2) : IsTopOf (fun p : ℝ × ℝ => weibLikOf D p.1 p.2) (Ioi 0 ×ˢ Ioi 0) (toRates q) := by
  have hq : q ∈ Ioi (0:ℝ) ×ˢ Ioi (0:ℝ) := ⟨ht.1, ht.2.1⟩
  refine ⟨toRates.map_source hq, ?_⟩
  have c := (toRates.continuousAt_symm (toRates.map_source hq)).tendsto
  rw [toRates.left_inv hq] at c
  filter_upwards [c.eventually ht.2.2] with y hy my
  have e := lik_rates D (toRates.map_target my)
  rw [toRates.right_inv my] at e
  exact e.trans_le (hy.trans (lik_rates D hq).ge)

/-- The count in the shape and the rate is the count of `Definitions.lean`, in the scale and the shape. -/
lemma to_scale {D : ι → Row} {W : Watched ι} (h : Counted W e n (fun q => weibLikOf D q.1 q.2) (Ioi 0 ×ˢ Ioi 0)) :
    {q : ℝ × ℝ | IsPeak (rowsOf D) q.1 q.2}.encard = (Falling W e n).encard ∧ ∀ α β, IsTop (rowsOf D) α β → IsPeak (rowsOf D) α β := by
  constructor
  · rw [← h.1]
    have : {q | IsPeakOf (fun q : ℝ × ℝ => weibLikOf D q.1 q.2) (Ioi 0 ×ˢ Ioi 0) q} = toRates '' {q : ℝ × ℝ | IsPeak (rowsOf D) q.1 q.2} := by
      ext p
      constructor
      · intro hp
        have m := toRates.map_target hp.1
        refine ⟨toRates.symm p, (peak_rates D m).mpr ?_, toRates.right_inv hp.1⟩
        rw [toRates.right_inv hp.1]; exact hp
      · rintro ⟨q, hq, rfl⟩
        exact (peak_rates D ⟨hq.1, hq.2.1⟩).mp hq
    have inj : InjOn toRates {q : ℝ × ℝ | IsPeak (rowsOf D) q.1 q.2} := toRates.injOn.mono (show {q : ℝ × ℝ | IsPeak (rowsOf D) q.1 q.2} ⊆ Ioi 0 ×ˢ Ioi 0 from fun a ha => ⟨ha.1, ha.2.1⟩)
    rw [this, inj.encard_image]
  · intro α β ht
    exact (peak_rates D (q := (α, β)) ⟨ht.1, ht.2.1⟩).mpr (h.2.1 _ (top_rates D (q := (α, β)) ht))

/-- The lower end of Theorem 4 for a Weibull: `b₀` is one by (b), or by (c). -/
def LowEnd (D : ι → Row) (b₀ : ℝ) : Prop :=
  0 < (weibUnits D).highSum b₀ ∨
    openOnes D = ∅ ∧ (∀ i ∈ shutOnes D, 0 < (D i).l) ∧ ∃ j, (D j).l = 0 ∧
      ∑ i ∈ shutOnes D, (D i).n * (b₀ * (log (windowEnd (D i)) - log (D i).l) * exp (b₀ * max (log (windowEnd (D i)) - log (D j).aliveAt) 0)) < 2 * (D j).n

/-- **Theorem 5** of counting_peaks.rst for a Weibull, from a `b₀` of Theorem 4 (b) or (c): the likelihood has as many peaks, in the scale and the shape, as there are steps of the third kind with `g > 0` at the left end and `g < 0` at the right, and no
other tops; and as many other points with both slopes 0 (in the shape and the rate) as there are steps with the signs the other way round. -/
theorem weibull_count {D : ι → Row} (h : ∀ i, (D i).Through) (hf : ∃ i x, (D i).seen = .failedAt x) (hn : 0 < n) (order : ∀ i < n, e i < e (i + 1)) (h0 : 0 < e 0) (hlast : 0 < e n) (kinds : Kinds (weibUnits D) e n) (low : LowEnd D (e 0))
    (top : (weibUnits D).lowSum (e n) < 0) :
    ({q : ℝ × ℝ | IsPeak (rowsOf D) q.1 q.2}.encard = (Falling (weibUnits D) e n).encard ∧ ∀ α β, IsTop (rowsOf D) α β → IsPeak (rowsOf D) α β) ∧ Counted (weibUnits D) e n (fun q => weibLikOf D q.1 q.2) (Ioi 0 ×ˢ Ioi 0) := by
  have g := weib_good h hf
  have c : Counted (weibUnits D) e n (fun q => weibLikOf D q.1 q.2) (Ioi 0 ×ˢ Ioi 0) := by
    refine counted g (convex_Ioi 0) isOpen_Ioi (Subset.refl _) hn order (fun b hb => h0.trans hb.1) kinds (fun b z => ?_) hlast top fun b hb θ hθ => weib_lik h hb hθ
    by_contra hc
    obtain ⟨b1, b2⟩ := zero_best g z
    rcases low with low | ⟨hO, hU, j, hj, ineq⟩
    · have := slope_above g (convex_Ioi 0) h0 low z.2.1.1 (not_le.mp hc).le b1
      linarith
    · exact weib_none h hf hO hj hU ineq z.2.1.1 (not_le.mp hc).le ⟨_, b1⟩
  exact ⟨to_scale c, c⟩

/-- The units of a Weibull that all entered late, on the line of the logs of the ages: the shape may go through 0. -/
noncomputable def lateUnits (D : ι → Row) : Watched ι := onLine (openOnes D) (shutOnes D) (fun i => (D i).n) (fun i => log (D i).l) (fun i => log (D i).aliveAt) fun i => log (windowEnd (D i))

lemma late_lik {D : ι → Row} (h : ∀ i, (D i).Through) (late : ∀ i, 0 < (D i).l) : ∀ b, 0 < b → ∀ θ, 0 < θ → weibLikOf D b θ = (lateUnits D).lik b θ - ∑ i, (D i).n * ((D i).exact * log (D i).aliveAt) := by
  intro b hb θ hθ
  have lx : ∀ i, log (D i).l < log (D i).aliveAt := fun i => log_lt_log (late i) (h i).2.1
  have xr : ∀ i ∈ shutOnes D, log (D i).aliveAt ≤ log (windowEnd (D i)) := fun i hi => log_le_log ((late i).trans (h i).2.1) (shut_end h hi).1
  have e0 : ∀ i, ageSize (log (D i).l) (log (D i).aliveAt) b = hazSize (D i).l (D i).aliveAt b := fun i => by
    rw [ageSize_haz (lx i) hb, exp_log (late i), exp_log ((late i).trans (h i).2.1)]
  have e1 : ∀ i ∈ shutOnes D, ageSize (log (D i).l) (log (windowEnd (D i))) b = hazSize (D i).l (windowEnd (D i)) b := fun i hi => by
    rw [ageSize_haz ((lx i).trans_le (xr i hi)) hb, exp_log (late i), exp_log (((late i).trans (h i).2.1).trans_le (shut_end h hi).1)]
  have s0 : (lateUnits D).A b = (weibUnits D).A b := Finset.sum_congr rfl fun i _ => congrArg ((D i).n * ·) (e0 i)
  have s1 : ∑ i ∈ shutOnes D, (D i).n * (log θ + b * log (D i).aliveAt - log (1 - exp (-(θ * ageSize (log (D i).l) (log (windowEnd (D i))) b)))) =
      ∑ i ∈ shutOnes D, (D i).n * (log θ + b * log (D i).aliveAt - log (1 - exp (-(θ * hazSize (D i).l (windowEnd (D i)) b)))) := Finset.sum_congr rfl fun i hi => by rw [e1 i hi]
  have s2 : (lateUnits D).lik b θ = (weibUnits D).lik b θ := by
    show (∑ i ∈ openOnes D, (D i).n * (log θ + b * log (D i).aliveAt)) + (∑ i ∈ shutOnes D, (D i).n * (log θ + b * log (D i).aliveAt - log (1 - exp (-(θ * ageSize (log (D i).l) (log (windowEnd (D i))) b))))) - θ * (lateUnits D).A b =
      (∑ i ∈ openOnes D, (D i).n * (log θ + b * log (D i).aliveAt)) + (∑ i ∈ shutOnes D, (D i).n * (log θ + b * log (D i).aliveAt - log (1 - exp (-(θ * hazSize (D i).l (windowEnd (D i)) b))))) - θ * (weibUnits D).A b
    rw [s1, s0]
  rw [weib_lik h hb hθ, s2]

/-- **Theorem 5** of counting_peaks.rst for a Weibull whose units all entered late: as `weibull_count`, with the count beginning at `b₀ = 0`. -/
theorem weibull_late_count {D : ι → Row} (h : ∀ i, (D i).Through) (late : ∀ i, 0 < (D i).l) (hf : ∃ i x, (D i).seen = .failedAt x) (hn : 0 < n) (order : ∀ i < n, e i < e (i + 1)) (h0 : e 0 = 0) (kinds : Kinds (lateUnits D) e n)
    (top : (lateUnits D).lowSum (e n) < 0) :
    ({q : ℝ × ℝ | IsPeak (rowsOf D) q.1 q.2}.encard = (Falling (lateUnits D) e n).encard ∧ ∀ α β, IsTop (rowsOf D) α β → IsPeak (rowsOf D) α β) ∧ Counted (lateUnits D) e n (fun q => weibLikOf D q.1 q.2) (Ioi 0 ×ˢ Ioi 0) := by
  have lx : ∀ i, log (D i).l < log (D i).aliveAt := fun i => log_lt_log (late i) (h i).2.1
  have xr : ∀ i ∈ shutOnes D, log (D i).aliveAt ≤ log (windowEnd (D i)) := fun i hi => log_le_log ((late i).trans (h i).2.1) (shut_end h hi).1
  have g : Good (lateUnits D) := onLine_good ones_disjoint (ones_some hf) (fun i => (h i).1.1) lx xr
  have eq := late_lik h late
  have c : Counted (lateUnits D) e n (fun q => weibLikOf D q.1 q.2) (Ioi 0 ×ˢ Ioi 0) :=
    counted g convex_univ isOpen_Ioi (subset_univ _) hn order (fun b hb => by have := hb.1; rw [h0] at this; exact this) kinds (fun b z => by rw [h0]; exact (show (0:ℝ) < b from z.1).le) (mem_univ _) top eq
  exact ⟨to_scale c, c⟩

end Surpyval.CountingPeaksCount

#print axioms Surpyval.CountingPeaksCount.gompertz_count
#print axioms Surpyval.CountingPeaksCount.weibull_count
#print axioms Surpyval.CountingPeaksCount.weibull_late_count
