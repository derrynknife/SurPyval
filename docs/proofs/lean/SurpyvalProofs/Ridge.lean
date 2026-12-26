import Mathlib

/-!
# The peaks of a likelihood with a ridge

Theorem 1 (a) and (b) of `docs/proofs/counting_peaks.rst`, for any function of two numbers.

`ℓ b a` is the log-likelihood, for `b` in `I` and `a` in `J`, two open sets (on the page, open
intervals; that they have no gaps is not needed).
-/

open Set Filter Topology

namespace Surpyval

/-- A *peak* of `f`: `x` is a point of `S` with a neighbourhood in which every other point of `S` is lower. -/
def IsPeakOf {X : Type*} [TopologicalSpace X] (f : X → ℝ) (S : Set X) (x : X) : Prop :=
  x ∈ S ∧ ∀ᶠ y in 𝓝 x, y ∈ S → y ≠ x → f y < f x

/-- A *top* of `f`: `x` is a point of `S` with a neighbourhood in which no point of `S` is higher. -/
def IsTopOf {X : Type*} [TopologicalSpace X] (f : X → ℝ) (S : Set X) (x : X) : Prop :=
  x ∈ S ∧ ∀ᶠ y in 𝓝 x, y ∈ S → f y ≤ f x

/-- `f` rises strictly on `J` up to `a`, a point of `J`, and falls strictly from there on. -/
def RisesFalls (f : ℝ → ℝ) (J : Set ℝ) (a : ℝ) : Prop :=
  a ∈ J ∧ StrictMonoOn f (J ∩ Iic a) ∧ StrictAntiOn f (J ∩ Ici a)

/-- **(H)** For every `b` in `I`, `ℓ b` rises strictly up to some point of `J` and falls strictly
from there on, or it is strictly monotone on all of `J`. -/
def HasRidge (ℓ : ℝ → ℝ → ℝ) (I J : Set ℝ) : Prop :=
  ∀ b ∈ I, (∃ a, RisesFalls (ℓ b) J a) ∨ StrictMonoOn (ℓ b) J ∨ StrictAntiOn (ℓ b) J

/-- `R`: the `b` in `I` of the first kind. -/
def ridgeSet (ℓ : ℝ → ℝ → ℝ) (I J : Set ℝ) : Set ℝ :=
  {b | b ∈ I ∧ ∃ a, RisesFalls (ℓ b) J a}

open Classical in
/-- `a(b)`: the best `a` at `b` (and 0 where there is none). -/
noncomputable def bestAt (ℓ : ℝ → ℝ → ℝ) (J : Set ℝ) (b : ℝ) : ℝ :=
  if h : ∃ a, RisesFalls (ℓ b) J a then h.choose else 0

/-- `ℓ*(b)`: the highest value at `b`. -/
noncomputable def curve (ℓ : ℝ → ℝ → ℝ) (J : Set ℝ) (b : ℝ) : ℝ := ℓ b (bestAt ℓ J b)

variable {ℓ : ℝ → ℝ → ℝ} {I J : Set ℝ}

/-- Every other value is lower than that at the best `a`. -/
lemma RisesFalls.lt {f : ℝ → ℝ} {a a' : ℝ} (h : RisesFalls f J a) (ha' : a' ∈ J)
    (hne : a' ≠ a) : f a' < f a := by
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · exact h.2.1 ⟨ha', hlt.le⟩ ⟨h.1, le_refl a⟩ hlt
  · exact h.2.2 ⟨h.1, le_refl a⟩ ⟨ha', hgt.le⟩ hgt

lemma RisesFalls.le {f : ℝ → ℝ} {a a' : ℝ} (h : RisesFalls f J a) (ha' : a' ∈ J) :
    f a' ≤ f a := by
  rcases eq_or_ne a' a with rfl | hne
  · exact le_rfl
  · exact (h.lt ha' hne).le

lemma RisesFalls.unique {f : ℝ → ℝ} {a a' : ℝ} (h : RisesFalls f J a) (h' : RisesFalls f J a') :
    a = a' := by
  by_contra hne
  exact lt_asymm (h.lt h'.1 (Ne.symm hne)) (h'.lt h.1 hne)

lemma ridge_spec {b : ℝ} (h : ∃ a, RisesFalls (ℓ b) J a) :
    RisesFalls (ℓ b) J (bestAt ℓ J b) := by
  unfold bestAt; rw [dite_eq_left h]; exact h.choose_spec

/-- Near a `b₀` with a best `a₀` every `b` has a best `a`, and it is near `a₀`. -/
lemma ridge_near (hI : IsOpen I) (hJ : IsOpen J)
    (hc : ContinuousOn (fun q : ℝ × ℝ => ℓ q.1 q.2) (I ×ˢ J)) (H : HasRidge ℓ I J)
    {b₀ : ℝ} (hb₀ : b₀ ∈ ridgeSet ℓ I J) {ε : ℝ} (hε : 0 < ε) :
    ∀ᶠ b in 𝓝 b₀, b ∈ ridgeSet ℓ I J ∧ |bestAt ℓ J b - bestAt ℓ J b₀| < ε := by
  obtain ⟨hbI, hex⟩ := hb₀
  have h₀ := ridge_spec hex
  set a₀ := bestAt ℓ J b₀ with ha₀
  obtain ⟨r, hr, hball⟩ := Metric.isOpen_iff.mp hJ a₀ h₀.1
  obtain ⟨δ, hδ, hδr, hδε⟩ : ∃ δ : ℝ, 0 < δ ∧ δ < r ∧ δ < ε := by
    obtain ⟨δ, h1, h2⟩ := exists_between (lt_min hr hε)
    exact ⟨δ, h1, lt_of_lt_of_le h2 (min_le_left _ _), lt_of_lt_of_le h2 (min_le_right _ _)⟩
  have hup : a₀ + δ ∈ J := hball (by
    rw [Metric.mem_ball, Real.dist_eq, add_sub_cancel_left, abs_of_pos hδ]; exact hδr)
  have hdown : a₀ - δ ∈ J := hball (by
    rw [Metric.mem_ball, Real.dist_eq, sub_sub_cancel_left, abs_neg, abs_of_pos hδ]; exact hδr)
  have cont : ∀ a ∈ J, ContinuousAt (fun b => ℓ b a) b₀ := by
    intro a ha
    have h1 : ContinuousAt (fun q : ℝ × ℝ => ℓ q.1 q.2) (b₀, a) :=
      hc.continuousAt ((hI.prod hJ).mem_nhds ⟨hbI, ha⟩)
    exact ContinuousAt.comp (f := fun b : ℝ => (b, a)) h1 (by fun_prop)
  have e1 := (cont _ hup).eventually_lt (cont _ h₀.1) (h₀.lt hup (by linarith))
  have e2 := (cont _ hdown).eventually_lt (cont _ h₀.1) (h₀.lt hdown (by linarith))
  filter_upwards [e1, e2, hI.mem_nhds hbI] with b h1 h2 hb
  have hexb : ∃ a, RisesFalls (ℓ b) J a := by
    rcases H b hb with h | h | h
    · exact h
    · exact absurd (h h₀.1 hup (by linarith)) (not_lt.mpr h1.le)
    · exact absurd (h hdown h₀.1 (by linarith)) (not_lt.mpr h2.le)
  have hs := ridge_spec hexb
  refine ⟨⟨hb, hexb⟩, lt_trans ?_ hδε⟩
  rw [abs_lt]
  constructor
  · by_contra hcon
    have hle : bestAt ℓ J b ≤ a₀ - δ := by linarith [not_lt.mp hcon]
    exact absurd (hs.2.2 ⟨hdown, hle⟩ ⟨h₀.1, by simp only [mem_Ici]; linarith⟩ (by linarith))
      (not_lt.mpr h2.le)
  · by_contra hcon
    have hle : a₀ + δ ≤ bestAt ℓ J b := by linarith [not_lt.mp hcon]
    exact absurd (hs.2.1 ⟨h₀.1, by simp only [mem_Iic]; linarith⟩ ⟨hup, hle⟩ (by linarith))
      (not_lt.mpr h1.le)

/-- **Theorem 1 (a).** `R` is open, and `a(b)` and `ℓ*` are continuous on it. -/
theorem ridge_continuous (hI : IsOpen I) (hJ : IsOpen J)
    (hc : ContinuousOn (fun q : ℝ × ℝ => ℓ q.1 q.2) (I ×ˢ J)) (H : HasRidge ℓ I J) :
    IsOpen (ridgeSet ℓ I J) ∧ ContinuousOn (bestAt ℓ J) (ridgeSet ℓ I J) ∧
      ContinuousOn (curve ℓ J) (ridgeSet ℓ I J) := by
  have cr : ∀ b ∈ ridgeSet ℓ I J, ContinuousAt (bestAt ℓ J) b := by
    intro b hb
    rw [Metric.continuousAt_iff']
    intro ε hε
    filter_upwards [ridge_near hI hJ hc H hb hε] with b' h
    rw [Real.dist_eq]; exact h.2
  refine ⟨isOpen_iff_mem_nhds.mpr fun b hb => ?_,
    fun b hb => (cr b hb).continuousWithinAt, fun b hb => ContinuousAt.continuousWithinAt ?_⟩
  · filter_upwards [ridge_near hI hJ hc H hb one_pos] with b' h using h.1
  · have h1 : ContinuousAt (fun q : ℝ × ℝ => ℓ q.1 q.2) (b, bestAt ℓ J b) :=
      hc.continuousAt ((hI.prod hJ).mem_nhds ⟨hb.1, (ridge_spec hb.2).1⟩)
    exact ContinuousAt.comp (f := fun b : ℝ => (b, bestAt ℓ J b)) h1
      (continuousAt_id.prodMk (cr b hb))

/-- A top is on the ridge. -/
lemma IsTopOf.on_ridge (hJ : IsOpen J) (H : HasRidge ℓ I J) {b a : ℝ}
    (h : IsTopOf (fun q : ℝ × ℝ => ℓ q.1 q.2) (I ×ˢ J) (b, a)) :
    b ∈ ridgeSet ℓ I J ∧ a = bestAt ℓ J b := by
  obtain ⟨⟨hb, ha⟩, hev⟩ := h
  simp only at hb ha
  have hs : ∀ᶠ a' in 𝓝 a, a' ∈ J ∧ ℓ b a' ≤ ℓ b a := by
    have h1 : Tendsto (fun a' : ℝ => (b, a')) (𝓝 a) (𝓝 (b, a)) :=
      Continuous.tendsto (by fun_prop) a
    filter_upwards [h1.eventually hev, hJ.mem_nhds ha] with a' h2 h3
    exact ⟨h3, h2 ⟨hb, h3⟩⟩
  obtain ⟨u, ⟨huJ, hu⟩, hau⟩ :=
    ((hs.filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin (s := Ioi a))).exists
  obtain ⟨d, ⟨hdJ, hd⟩, hda⟩ :=
    ((hs.filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin (s := Iio a))).exists
  have hex : ∃ a, RisesFalls (ℓ b) J a := by
    rcases H b hb with h | h | h
    · exact h
    · exact absurd (h ha huJ hau) (not_lt.mpr hu)
    · exact absurd (h hdJ ha hda) (not_lt.mpr hd)
  have hr := ridge_spec hex
  refine ⟨⟨hb, hex⟩, ?_⟩
  rcases lt_trichotomy a (bestAt ℓ J b) with hlt | heq | hgt
  · exfalso
    obtain ⟨u, ⟨⟨huJ, hu⟩, hur⟩, hau⟩ :=
      (((hs.and (Iio_mem_nhds hlt)).filter_mono nhdsWithin_le_nhds).and
        (self_mem_nhdsWithin (s := Ioi a))).exists
    exact absurd (hr.2.1 ⟨ha, hlt.le⟩ ⟨huJ, le_of_lt hur⟩ hau) (not_lt.mpr hu)
  · exact heq
  · exfalso
    obtain ⟨d, ⟨⟨hdJ, hd⟩, hdr⟩, hda⟩ :=
      (((hs.and (Ioi_mem_nhds hgt)).filter_mono nhdsWithin_le_nhds).and
        (self_mem_nhdsWithin (s := Iio a))).exists
    exact absurd (hr.2.2 ⟨hdJ, le_of_lt hdr⟩ ⟨ha, hgt.le⟩ hda) (not_lt.mpr hd)

lemma IsPeakOf.isTop {X : Type*} [TopologicalSpace X] {f : X → ℝ} {S : Set X} {x : X}
    (h : IsPeakOf f S x) : IsTopOf f S x := by
  refine ⟨h.1, ?_⟩
  filter_upwards [h.2] with y hy hyS
  rcases eq_or_ne y x with rfl | hne
  · exact le_rfl
  · exact (hy hyS hne).le

/-- Going along the ridge, `(b', a(b'))` is near `(b, a(b))` for `b'` near `b`. -/
lemma tendsto_ridge (hI : IsOpen I) (hJ : IsOpen J)
    (hc : ContinuousOn (fun q : ℝ × ℝ => ℓ q.1 q.2) (I ×ˢ J)) (H : HasRidge ℓ I J)
    {b : ℝ} (hb : b ∈ ridgeSet ℓ I J) :
    Tendsto (fun b' => (b', bestAt ℓ J b')) (𝓝 b) (𝓝 (b, bestAt ℓ J b)) := by
  obtain ⟨ho, hr, -⟩ := ridge_continuous hI hJ hc H
  exact continuousAt_id.prodMk (hr.continuousAt (ho.mem_nhds hb))

/-- **Theorem 1 (b), for tops.** -/
theorem isTop_iff (hI : IsOpen I) (hJ : IsOpen J)
    (hc : ContinuousOn (fun q : ℝ × ℝ => ℓ q.1 q.2) (I ×ˢ J)) (H : HasRidge ℓ I J) {b a : ℝ} :
    IsTopOf (fun q : ℝ × ℝ => ℓ q.1 q.2) (I ×ˢ J) (b, a) ↔
      b ∈ ridgeSet ℓ I J ∧ a = bestAt ℓ J b ∧ IsTopOf (curve ℓ J) (ridgeSet ℓ I J) b := by
  constructor
  · intro h
    obtain ⟨hb, rfl⟩ := h.on_ridge hJ H
    refine ⟨hb, rfl, hb, ?_⟩
    filter_upwards [(tendsto_ridge hI hJ hc H hb).eventually h.2] with b' h' hb'
    exact h' ⟨hb'.1, (ridge_spec hb'.2).1⟩
  · rintro ⟨hb, rfl, -, hev⟩
    refine ⟨⟨hb.1, (ridge_spec hb.2).1⟩, ?_⟩
    have ho := (ridge_continuous hI hJ hc H).1
    have h1 : Tendsto (Prod.fst : ℝ × ℝ → ℝ) (𝓝 (b, bestAt ℓ J b)) (𝓝 b) :=
      continuous_fst.tendsto _
    filter_upwards [h1.eventually hev, h1.eventually (ho.mem_nhds hb)] with q hq hqR hqS
    exact ((ridge_spec hqR.2).le hqS.2).trans (hq hqR)

/-- **Theorem 1 (b).** `(b, a)` is a peak of `ℓ` if and only if `b ∈ R`, `a = a(b)`, and `b` is a
peak of `ℓ*`. -/
theorem isPeak_iff (hI : IsOpen I) (hJ : IsOpen J)
    (hc : ContinuousOn (fun q : ℝ × ℝ => ℓ q.1 q.2) (I ×ˢ J)) (H : HasRidge ℓ I J) {b a : ℝ} :
    IsPeakOf (fun q : ℝ × ℝ => ℓ q.1 q.2) (I ×ˢ J) (b, a) ↔
      b ∈ ridgeSet ℓ I J ∧ a = bestAt ℓ J b ∧ IsPeakOf (curve ℓ J) (ridgeSet ℓ I J) b := by
  constructor
  · intro h
    obtain ⟨hb, rfl⟩ := h.isTop.on_ridge hJ H
    refine ⟨hb, rfl, hb, ?_⟩
    filter_upwards [(tendsto_ridge hI hJ hc H hb).eventually h.2] with b' h' hb' hne
    exact h' ⟨hb'.1, (ridge_spec hb'.2).1⟩ (fun he => hne (congrArg Prod.fst he))
  · rintro ⟨hb, rfl, -, hev⟩
    refine ⟨⟨hb.1, (ridge_spec hb.2).1⟩, ?_⟩
    have ho := (ridge_continuous hI hJ hc H).1
    have h1 : Tendsto (Prod.fst : ℝ × ℝ → ℝ) (𝓝 (b, bestAt ℓ J b)) (𝓝 b) :=
      continuous_fst.tendsto _
    filter_upwards [h1.eventually hev, h1.eventually (ho.mem_nhds hb)] with q hq hqR hqS hne
    obtain ⟨b', a'⟩ := q
    rcases eq_or_ne b' b with rfl | hb'
    · exact (ridge_spec hqR.2).lt hqS.2 (fun he => hne (congrArg (Prod.mk b') he))
    · exact lt_of_le_of_lt ((ridge_spec hqR.2).le hqS.2) (hq hqR hb')

/-- The peaks of `ℓ` are one to one with those of the curve: each is over its own `b`, and over
each peak of the curve there is one. -/
theorem peaks_bijOn (hI : IsOpen I) (hJ : IsOpen J)
    (hc : ContinuousOn (fun q : ℝ × ℝ => ℓ q.1 q.2) (I ×ˢ J)) (H : HasRidge ℓ I J) :
    BijOn Prod.fst {q | IsPeakOf (fun q : ℝ × ℝ => ℓ q.1 q.2) (I ×ˢ J) q}
      {b | IsPeakOf (curve ℓ J) (ridgeSet ℓ I J) b} := by
  refine ⟨?_, ?_, ?_⟩
  · rintro ⟨b, a⟩ h
    exact ((isPeak_iff hI hJ hc H).mp h).2.2
  · rintro ⟨b, a⟩ h ⟨b', a'⟩ h' (rfl : b = b')
    rw [((isPeak_iff hI hJ hc H).mp h).2.1, ((isPeak_iff hI hJ hc H).mp h').2.1]
  · intro b h
    exact ⟨(b, bestAt ℓ J b), (isPeak_iff hI hJ hc H).mpr ⟨h.1, rfl, h⟩, rfl⟩

/-- So there are as many of the one as of the other (`⊤` if there is no end of them). -/
theorem peaks_encard (hI : IsOpen I) (hJ : IsOpen J)
    (hc : ContinuousOn (fun q : ℝ × ℝ => ℓ q.1 q.2) (I ×ˢ J)) (H : HasRidge ℓ I J) :
    {q | IsPeakOf (fun q : ℝ × ℝ => ℓ q.1 q.2) (I ×ˢ J) q}.encard =
      {b | IsPeakOf (curve ℓ J) (ridgeSet ℓ I J) b}.encard := by
  have h := peaks_bijOn hI hJ hc H
  rw [← h.image_eq, h.injOn.encard_image]

end Surpyval

#print axioms Surpyval.ridge_continuous
#print axioms Surpyval.isTop_iff
#print axioms Surpyval.isPeak_iff
#print axioms Surpyval.peaks_bijOn
#print axioms Surpyval.peaks_encard
