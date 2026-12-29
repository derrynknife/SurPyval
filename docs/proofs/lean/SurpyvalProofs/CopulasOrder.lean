import SurpyvalProofs.CopulasBest

/-!
# Dependence raises the chance that all are below, and that all are above

`docs/proofs/copulas.rst`, Lemma 7, for a generator that moves with a parameter. The page takes a
mixture (Bernstein's theorem). Here the slope in the parameter is a sum of products of differences of
two functions, `f = -psi'` and the slope `h` of `tau` in the parameter, each of which is not below 0:
only the signs of the differences are used, and no theorem on mixtures.
-/

open Set Filter Topology

namespace Surpyval.CopulasOrder

/-! ## Differences -/

/-- The difference of `f` at 0 over all the steps of the list: for one step `f 0 - f t`. -/
def diff : List ℝ → (ℝ → ℝ) → ℝ
  | [], f => f 0
  | t :: l, f => diff l f - diff l fun x => f (x + t)

lemma diff_sub (l : List ℝ) (f g : ℝ → ℝ) : diff l (fun x => f x - g x) = diff l f - diff l g := by
  induction l generalizing f g with
  | nil => rfl
  | cons t l ih => simp only [diff, ih]; ring

lemma diff_add (l : List ℝ) (f g : ℝ → ℝ) : diff l (fun x => f x + g x) = diff l f + diff l g := by
  induction l generalizing f g with
  | nil => rfl
  | cons t l ih => simp only [diff, ih]; ring

/-- No difference of `f` is below 0, from any point on. -/
def Fine (f : ℝ → ℝ) : Prop :=
  ∀ l : List ℝ, (∀ t ∈ l, 0 < t) → ∀ x ≥ 0, 0 ≤ diff l fun y => f (y + x)

lemma Fine.diff {f : ℝ → ℝ} (h : Fine f) {l : List ℝ} (hl : ∀ t ∈ l, 0 < t) :
    0 ≤ CopulasOrder.diff l f := by
  simpa using h l hl 0 le_rfl

lemma Fine.step {f : ℝ → ℝ} (h : Fine f) {t : ℝ} (ht : 0 < t) : Fine fun x => f x - f (x + t) := by
  intro l hl x hx
  have := h (t :: l) (by simpa using ⟨ht, hl⟩) x hx
  simp only [CopulasOrder.diff] at this
  rw [diff_sub]
  convert this using 5
  ring

lemma Fine.shift {f : ℝ → ℝ} (h : Fine f) {t : ℝ} (ht : 0 ≤ t) : Fine fun x => f (x + t) := by
  intro l hl x hx
  have := h l hl (x + t) (by linarith)
  simpa only [add_assoc] using this

/-- One step of a product. -/
lemma diff_mul (t : ℝ) (l : List ℝ) (f g : ℝ → ℝ) : diff (t :: l) (fun x => f x * g x)
    = diff l (fun x => (f x - f (x + t)) * g x)
      + diff l (fun x => f (x + t) * (g x - g (x + t))) := by
  simp only [diff]
  rw [← diff_sub, ← diff_add]
  congr 1; funext x; ring

lemma mul_fine {l : List ℝ} (hl : ∀ t ∈ l, 0 < t) {f g : ℝ → ℝ} (hf : Fine f) (hg : Fine g) :
    0 ≤ diff l fun x => f x * g x := by
  induction l generalizing f g with
  | nil => exact mul_nonneg (hf.diff (l := []) (by simp)) (hg.diff (l := []) (by simp))
  | cons t l ih =>
    have ht := hl t List.mem_cons_self
    have hl' := fun s hs => hl s (List.mem_cons_of_mem _ hs)
    rw [diff_mul]
    exact add_nonneg (ih hl' (hf.step ht) hg) (ih hl' (hf.shift ht.le) (hg.step ht))

lemma mul_once {l : List ℝ} (hl : ∀ t ∈ l, 0 < t) {f g : ℝ → ℝ} (hf : Fine f)
    (hg : ∀ s > 0, Fine fun x => g x - g (x + s)) :
    g 0 * diff l f ≤ diff l fun x => f x * g x := by
  induction l generalizing f with
  | nil => simp only [diff]; exact (mul_comm _ _).le
  | cons t l ih =>
    have ht := hl t List.mem_cons_self
    have hl' := fun s hs => hl s (List.mem_cons_of_mem _ hs)
    rw [diff_mul]
    have h1 := ih hl' (hf.step ht)
    have h2 := mul_fine hl' (hf.shift ht.le) (hg t ht)
    rw [diff_sub] at h1
    simp only [diff]; linarith

/-- The part of the slope that comes from the steps themselves. -/
def part (h : ℝ → ℝ) : List ℝ → (ℝ → ℝ) → ℝ
  | [], _ => 0
  | t :: l, f => part h l (fun x => f x - f (x + t)) + (h 0 - h t) * diff l fun x => f (x + t)

lemma part_sub (h : ℝ → ℝ) (l : List ℝ) (f g : ℝ → ℝ) :
    part h l (fun x => f x - g x) = part h l f - part h l g := by
  induction l generalizing f g with
  | nil => simp [part]
  | cons t l ih =>
    simp only [part]
    rw [diff_sub, ih, ih, ih, ih, ih]; ring

/-- `h` has no difference of two steps or more below 0. -/
def Bends (h : ℝ → ℝ) : Prop :=
  ∀ s > 0, ∀ t > 0, Fine fun x => (h x - h (x + s)) - (h (x + t) - h (x + t + s))

lemma mul_twice {l : List ℝ} (hl : ∀ t ∈ l, 0 < t) {f h : ℝ → ℝ}
    (hf : ∀ t > 0, Fine fun x => f (x + t)) (hh : Bends h) :
    h 0 * diff l f + part h l f ≤ diff l fun x => f x * h x := by
  induction l generalizing f with
  | nil => simp only [diff, part]; exact (by ring : h 0 * f 0 + 0 = f 0 * h 0).le
  | cons t l ih =>
    have ht := hl t List.mem_cons_self
    have hl' := fun s hs => hl s (List.mem_cons_of_mem _ hs)
    rw [diff_mul]
    have h1 := ih hl' (f := fun x => f x - f (x + t)) fun s hs => by
      have := (hf s hs).step ht
      convert this using 4; ring
    have h2 := mul_once hl' (hf t ht) (hh t ht)
    rw [diff_sub] at h1
    simp only [diff, part, zero_add] at h1 h2 ⊢; linarith

/-- The sum over all choices of steps of `±f` at their sum times `c` and the sum of their `h`. -/
def total (h : ℝ → ℝ) : List ℝ → (ℝ → ℝ) → ℝ → ℝ
  | [], f, c => f 0 * c
  | t :: l, f, c => total h l f c - total h l (fun x => f (x + t)) (c + h t)

lemma total_eq {h : ℝ → ℝ} (h0 : h 0 = 0) (l : List ℝ) (f : ℝ → ℝ) (c : ℝ) :
    total h l f c = c * diff l f + part h l f := by
  induction l generalizing f c with
  | nil => simp only [total, diff, part]; ring
  | cons t l ih => simp only [total, diff, part, ih, part_sub, h0]; ring

lemma total_le {h : ℝ → ℝ} (h0 : h 0 = 0) (hh : Bends h) {l : List ℝ} (hl : ∀ t ∈ l, 0 < t)
    {f : ℝ → ℝ} (hf : ∀ t > 0, Fine fun x => f (x + t)) :
    total h l f 0 ≤ diff l fun x => f x * h x := by
  have := mul_twice hl hf hh
  rw [total_eq h0]; rw [h0] at this; linarith

/-- With `h 0 = 0`, `h` of a sum is at least the sum of the `h`. -/
lemma sum_le {h : ℝ → ℝ} (h0 : h 0 = 0) (hh : Bends h) {l : List ℝ} (hl : ∀ t ∈ l, 0 < t) :
    (l.map h).sum ≤ h l.sum := by
  induction l with
  | nil => simp [h0]
  | cons t l ih =>
    have ht := hl t List.mem_cons_self
    have hl' := fun s hs => hl s (List.mem_cons_of_mem _ hs)
    have h1 := ih hl'
    simp only [List.map_cons, List.sum_cons]
    rcases (List.sum_nonneg fun s hs => (hl' s hs).le).eq_or_lt with e | p
    · rw [← e] at h1 ⊢; rw [h0] at h1; rw [add_zero]; linarith
    · have := (hh _ p t ht).diff (l := []) (by simp)
      simp only [diff, zero_add, h0] at this
      linarith

/-! ## Derivatives that alternate in sign -/

/-- `f` is the first of a chain of derivatives that are not below 0 from the `m`-th on. -/
def Alternates (m : ℕ) (f : ℝ → ℝ) : Prop :=
  ∃ F : ℕ → ℝ → ℝ, CopulasRows.Chain F ∧ (∀ x > 0, F 0 x = f x) ∧ ∀ k ≥ m, ∀ x > 0, 0 ≤ F k x

lemma Alternates.step {m : ℕ} {f : ℝ → ℝ} (h : Alternates (m + 1) f) {t : ℝ} (ht : 0 < t) :
    Alternates m fun x => f x - f (x + t) := by
  obtain ⟨F, h1, h2, h3⟩ := h
  refine ⟨fun k x => F k x - F k (x + t), fun k x hx => ?_, fun x hx => ?_, fun k hk x hx => ?_⟩
  · exact ((h1 k x hx).fun_sub ((h1 k (x + t) (by linarith)).comp_add_const x t)).congr_deriv
      (by ring)
  · simp only [h2 x hx, h2 (x + t) (by linarith)]
  · have : AntitoneOn (F k) (Ioi 0) := by
      refine antitoneOn_of_deriv_nonpos (convex_Ioi 0)
        (fun s hs => (h1 k s hs).continuousAt.continuousWithinAt)
        (fun s hs => (h1 k s (by simpa using hs)).differentiableAt.differentiableWithinAt)
        fun s hs => ?_
      rw [interior_Ioi] at hs
      rw [(h1 k s hs).deriv]
      exact neg_nonpos.mpr (h3 (k + 1) (by omega) s hs)
    exact sub_nonneg.mpr (this (mem_Ioi.mpr hx) (mem_Ioi.mpr (by linarith)) (by linarith))

lemma Alternates.up {m : ℕ} {f : ℝ → ℝ} (h : Alternates m f) : Alternates (m + 1) f := by
  obtain ⟨F, h1, h2, h3⟩ := h
  exact ⟨F, h1, h2, fun k hk => h3 k (by omega)⟩

lemma Alternates.diff {f : ℝ → ℝ} (h : Alternates 0 f) {l : List ℝ} (hl : ∀ t ∈ l, 0 < t) :
    ∀ x > 0, 0 ≤ CopulasOrder.diff l fun y => f (y + x) := by
  induction l generalizing f with
  | nil =>
    intro x hx
    obtain ⟨F, -, h2, h3⟩ := h
    simp only [CopulasOrder.diff, zero_add]
    rw [← h2 x hx]; exact h3 0 le_rfl x hx
  | cons t l ih =>
    intro x hx
    have ht := hl t List.mem_cons_self
    have := ih (h.up.step ht) (fun s hs => hl s (List.mem_cons_of_mem _ hs)) x hx
    rw [diff_sub] at this
    simp only [CopulasOrder.diff]
    convert this using 5
    ring

lemma diff_cont {f : ℝ → ℝ} (hf : ContinuousOn f (Ici 0)) {l : List ℝ} (hl : ∀ t ∈ l, 0 < t) :
    ContinuousOn (fun x => diff l fun y => f (y + x)) (Ici 0) := by
  induction l generalizing f with
  | nil => simpa [diff] using hf
  | cons t l ih =>
    have ht := hl t List.mem_cons_self
    have hl' := fun s hs => hl s (List.mem_cons_of_mem _ hs)
    have h2 : ContinuousOn (fun x => f (x + t)) (Ici 0) :=
      hf.comp (by fun_prop) fun x hx => by simp only [mem_Ici] at hx ⊢; linarith
    refine ((ih hf hl').sub (ih h2 hl')).congr fun x _ => ?_
    simp only [diff, Pi.sub_apply]
    congr 2; funext y; congr 1; ring

/-- With `f` continuous at 0 the differences from 0 on are not below 0 either. -/
lemma Alternates.fine {f : ℝ → ℝ} (h : Alternates 0 f) (hf : ContinuousOn f (Ici 0)) : Fine f := by
  intro l hl x hx
  rcases (show (0 : ℝ) ≤ x from hx).eq_or_lt with rfl | hx
  · have c := (diff_cont hf hl 0 self_mem_Ici).mono_left (nhdsWithin_mono 0 Ioi_subset_Ici_self)
    exact ge_of_tendsto c (eventually_mem_nhdsWithin.mono fun x hx => h.diff hl x hx)
  · exact h.diff hl x hx

lemma Alternates.bends {h : ℝ → ℝ} (H : Alternates 2 h) (hc : ContinuousOn h (Ici 0)) : Bends h := by
  intro s hs t ht
  have s1 : ∀ a ≥ 0, ContinuousOn (fun x => h (x + a)) (Ici 0) := fun a ha =>
    hc.comp (by fun_prop) fun x hx => by simp only [mem_Ici] at hx ⊢; linarith
  refine ((H.step hs).step ht).fine ((hc.sub (s1 s hs.le)).sub ((s1 t ht.le).sub ?_))
  simpa only [add_assoc] using s1 (t + s) (by linarith)

lemma Fine.bends {g : ℝ → ℝ} (hg : Fine g) : Bends g := fun _ hs _ ht => (hg.step hs).step ht

lemma diff_scale (a : ℝ) (l : List ℝ) (f : ℝ → ℝ) : a * diff l f = diff l fun x => a * f x := by
  induction l generalizing f with
  | nil => rfl
  | cons t l ih => simp only [diff, mul_sub, ih]

lemma diff_congr {l : List ℝ} (hl : ∀ t ∈ l, 0 < t) {f g : ℝ → ℝ} (h : ∀ x ≥ 0, f x = g x) :
    diff l f = diff l g := by
  induction l generalizing f g with
  | nil => exact h 0 le_rfl
  | cons t l ih =>
    have ht := hl t List.mem_cons_self
    have hl' := fun s hs => hl s (List.mem_cons_of_mem _ hs)
    simp only [diff]
    rw [ih hl' h, ih hl' fun x hx => h (x + t) (by linarith)]

lemma Bends.scale {g h : ℝ → ℝ} (hg : Bends g) {a b : ℝ} (ha : 0 ≤ a)
    (e : ∀ x ≥ 0, h x = a * g x + b) : Bends h := by
  intro s hs t ht l hl x hx
  have key := mul_nonneg ha (hg s hs t ht l hl x hx)
  rw [diff_scale] at key
  rw [diff_congr hl (g := fun y => a * (g (y + x) - g (y + x + s)
    - (g (y + x + t) - g (y + x + t + s)))) fun y hy => ?_]
  · exact key
  · change h (y + x) - h (y + x + s) - (h (y + x + t) - h (y + x + t + s)) = _
    rw [e _ (by linarith), e _ (by linarith), e _ (by linarith), e _ (by linarith)]; ring

/-! ## Sums of `a k e^(-(k+1) x)` -/

/-- A power series in `e^(-x)` without a constant and with coefficients that are not below 0. -/
noncomputable def series (a : ℕ → ℝ) (x : ℝ) : ℝ := ∑' k : ℕ, a k * Real.exp (-((k + 1) * x))

lemma series_sum {a : ℕ → ℝ} (ha : ∀ k, 0 ≤ a k) (hs : Summable a) {x : ℝ} (hx : 0 ≤ x) :
    Summable fun k : ℕ => a k * Real.exp (-((k + 1) * x)) :=
  hs.of_nonneg_of_le (fun k => mul_nonneg (ha k) (Real.exp_pos _).le) fun k =>
    mul_le_of_le_one_right (ha k) (Real.exp_le_one_iff.mpr (neg_nonpos.mpr (by positivity)))

lemma series_shift (a : ℕ → ℝ) (x t : ℝ) :
    series a (x + t) = series (fun k => a k * Real.exp (-((k + 1) * t))) x := by
  refine tsum_congr fun k => ?_
  rw [mul_assoc, ← Real.exp_add]; congr 2; ring

lemma series_diff {l : List ℝ} (hl : ∀ t ∈ l, 0 < t) {a : ℕ → ℝ} (ha : ∀ k, 0 ≤ a k)
    (hs : Summable a) : 0 ≤ diff l (series a) := by
  induction l generalizing a with
  | nil => exact tsum_nonneg fun k => mul_nonneg (ha k) (Real.exp_pos _).le
  | cons t l ih =>
    have ht := hl t List.mem_cons_self
    have hl' := fun s hs => hl s (List.mem_cons_of_mem _ hs)
    have small : ∀ k : ℕ, Real.exp (-((k + 1) * t)) ≤ 1 := fun k =>
      Real.exp_le_one_iff.mpr (neg_nonpos.mpr (by positivity))
    have hb : ∀ k, 0 ≤ a k * Real.exp (-((k + 1) * t)) := fun k =>
      mul_nonneg (ha k) (Real.exp_pos _).le
    have hbs := series_sum ha hs ht.le
    have hc : ∀ k, 0 ≤ a k - a k * Real.exp (-((k + 1) * t)) := fun k =>
      sub_nonneg.mpr (mul_le_of_le_one_right (ha k) (small k))
    simp only [diff]
    rw [← diff_sub, diff_congr hl' (g := series fun k => a k - a k * Real.exp (-((k + 1) * t)))]
    · exact ih hl' hc (hs.sub hbs)
    · intro x hx
      rw [series_shift]
      simp only [series]
      rw [← (series_sum ha hs hx).tsum_sub (series_sum hb hbs hx)]
      exact tsum_congr fun k => by ring

lemma series_fine {a : ℕ → ℝ} (ha : ∀ k, 0 ≤ a k) (hs : Summable a) : Fine (series a) := by
  intro l hl x hx
  simp only [series_shift]
  exact series_diff hl (fun k => mul_nonneg (ha k) (Real.exp_pos _).le) (series_sum ha hs hx)

/-- `(1 - z) log (1 - z) / z = -1 + ∑ z^(k+1) / ((k+1) (k+2))` for `0 ≤ z < 1`. -/
lemma log_series {z : ℝ} (h0 : 0 < z) (h1 : z < 1) :
    HasSum (fun k : ℕ => z ^ (k + 1) / ((k + 1) * (k + 2))) (1 + (1 - z) * Real.log (1 - z) / z) := by
  have s := Real.hasSum_pow_div_log_of_abs_lt_one (abs_lt.mpr ⟨by linarith, h1⟩)
  have s1 := ((hasSum_nat_add_iff' 1).mpr s).div_const z
  convert s.sub s1 using 1
  · funext k
    have : z ≠ 0 := h0.ne'
    push_cast
    field_simp
    ring
  · have : z ≠ 0 := h0.ne'
    simp only [Finset.sum_range_one, Nat.cast_zero, zero_add, pow_one, div_one]
    field_simp
    ring

/-- The same at `z = 1`, where the logarithm is multiplied by 0. -/
lemma one_series : HasSum (fun k : ℕ => (1 : ℝ) / ((k + 1) * (k + 2))) 1 := by
  rw [hasSum_iff_tendsto_nat_of_nonneg fun k => by positivity]
  have e : ∀ n : ℕ, ∑ k ∈ Finset.range n, (1 : ℝ) / ((k + 1) * (k + 2)) = 1 - 1 / ((n : ℝ) + 1) := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Finset.sum_range_succ, ih]; push_cast; field_simp; ring
  simp only [e]
  simpa using (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).const_sub 1

/-! ## A generator that moves -/

/-- How `psi` and `tau` move with the parameter at `θ`: `h` is the slope of `tau` in it, as a function
of `t = tau u`, and `f` is minus the slope of `psi` in `t`. -/
structure Turns (psi tau : ℝ → ℝ → ℝ) (f h : ℝ → ℝ) (θ : ℝ) : Prop where
  outer : ∀ (T : ℝ → ℝ) (T' : ℝ), HasDerivAt T T' θ → 0 < T θ →
    HasDerivAt (fun s => psi s (T s)) (f (T θ) * (h (T θ) - T')) θ
  one : ∀ᶠ s in 𝓝 θ, psi s 0 = 1
  inner : ∀ u ∈ Ioo (0 : ℝ) 1, HasDerivAt (fun s => tau s u) (h (tau θ u)) θ
  pos : ∀ u ∈ Ioo (0 : ℝ) 1, 0 < tau θ u
  fine : ∀ t > 0, Fine fun x => f (x + t)
  zero : h 0 = 0
  bends : Bends h

section

variable {psi tau : ℝ → ℝ → ℝ} {f h : ℝ → ℝ} {θ : ℝ} (H : Turns psi tau f h θ)
include H

lemma Turns.steps {l : List ℝ} (hl : ∀ u ∈ l, u ∈ Ioo (0 : ℝ) 1) : ∀ t ∈ l.map (tau θ), 0 < t := by
  intro t ht
  obtain ⟨u, hu, rfl⟩ := List.mem_map.mp ht
  exact H.pos u (hl u hu)

lemma Turns.diff {l : List ℝ} (hl : ∀ u ∈ l, u ∈ Ioo (0 : ℝ) 1) (T : ℝ → ℝ) (T' : ℝ)
    (hT : HasDerivAt T T' θ) (h0 : 0 < T θ ∨ (∀ s, T s = 0) ∧ T' = 0) :
    HasDerivAt (fun s => CopulasOrder.diff (l.map (tau s)) fun x => psi s (x + T s))
      (CopulasOrder.diff (l.map (tau θ)) (fun x => f (x + T θ) * h (x + T θ))
        - total h (l.map (tau θ)) (fun x => f (x + T θ)) T') θ := by
  induction l generalizing T T' with
  | nil =>
    simp only [List.map_nil, CopulasOrder.diff, total, zero_add]
    rcases h0 with h0 | ⟨h0, h1⟩
    · exact (H.outer T T' hT h0).congr_deriv (by ring)
    · simp only [h0, h1, H.zero, mul_zero, sub_zero]
      exact (hasDerivAt_const θ (1 : ℝ)).congr_of_eventuallyEq H.one
  | cons u l ih =>
    have hu := hl u List.mem_cons_self
    have hl' := fun v hv => hl v (List.mem_cons_of_mem _ hv)
    have d2 := ih hl' (fun s => tau s u + T s) (h (tau θ u) + T') ((H.inner u hu).add hT) <| by
      left
      have := H.pos u hu
      rcases h0 with h0 | ⟨h0, -⟩
      · linarith
      · simpa [h0] using this
    have d1 := ih hl' T T' hT h0
    simp only [List.map_cons, CopulasOrder.diff, total, add_assoc]
    refine (d1.fun_sub d2).congr_deriv ?_
    rw [add_comm (h (tau θ u)) T']; ring

/-- The chance that all are above the points of `l`. -/
lemma Turns.above {l : List ℝ} (hl : ∀ u ∈ l, u ∈ Ioo (0 : ℝ) 1) :
    ∃ d ≥ 0, HasDerivAt (fun s => CopulasOrder.diff (l.map (tau s)) (psi s)) d θ := by
  have := H.diff hl (fun _ => 0) 0 (hasDerivAt_const θ 0) (Or.inr ⟨fun _ => rfl, rfl⟩)
  simp only [add_zero] at this
  exact ⟨_, sub_nonneg.mpr (total_le H.zero H.bends (H.steps hl) H.fine), this⟩

lemma Turns.sum {l : List ℝ} (hl : ∀ u ∈ l, u ∈ Ioo (0 : ℝ) 1) :
    HasDerivAt (fun s => (l.map (tau s)).sum) ((l.map (tau θ)).map h).sum θ := by
  induction l with
  | nil => simpa using hasDerivAt_const θ (0 : ℝ)
  | cons u l ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (H.inner u (hl u List.mem_cons_self)).add (ih fun v hv => hl v (List.mem_cons_of_mem _ hv))

/-- The chance that all are below them. -/
lemma Turns.below {l : List ℝ} (hl : ∀ u ∈ l, u ∈ Ioo (0 : ℝ) 1) :
    ∃ d ≥ 0, HasDerivAt (fun s => psi s (l.map (tau s)).sum) d θ := by
  cases l with
  | nil =>
    refine ⟨0, le_rfl, (hasDerivAt_const θ (1 : ℝ)).congr_of_eventuallyEq ?_⟩
    filter_upwards [H.one] with s hs using by simpa using hs
  | cons u l =>
    have st := H.steps hl
    have p : 0 < ((u :: l).map (tau θ)).sum := by
      have h1 := st (tau θ u) (by simp)
      have h2 : 0 ≤ (l.map (tau θ)).sum := List.sum_nonneg fun x hx => (st x (by simp at hx ⊢; tauto)).le
      simp only [List.map_cons, List.sum_cons]; linarith
    refine ⟨_, mul_nonneg ?_ ?_, H.outer _ _ (H.sum hl) p⟩
    · simpa [CopulasOrder.diff] using (H.fine _ p).diff (l := []) (by simp)
    · exact sub_nonneg.mpr (sum_le H.zero H.bends st)

end

end Surpyval.CopulasOrder
