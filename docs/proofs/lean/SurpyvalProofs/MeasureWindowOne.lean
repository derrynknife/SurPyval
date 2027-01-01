import SurpyvalProofs.MeasureWindowCells

/-!
# Units seen through windows: the Exponential and the Rayleigh

Theorem 35, part 2, and Theorem 36 of `docs/proofs/other_measures.rst` (section "Units seen through windows", `how="MSE"`), for the Weibull with its shape `β` held at one
number above 0 and only its scale `α` free. The Exponential `1 - exp (-r x)` is the one with `β = 1` and `α = 1 / r`, and the Rayleigh `1 - exp (-(x / s) ^ 2 / 2)` the one
with `β = 2` and `α = s √2`. The points and the measure `S` are those of `MeasureWindowSquares.lean`: the age `x i` in the window `(a i, b i]`, the plotted chance `p i`
and the weight `w i`.

**When there is a best answer.**

* `line_closure`: the laws that members come as near to as one likes, at the points, are the members and two more, the power law with their own `β`, `(x ^ β - a ^ β) /
  (b ^ β - a ^ β)` and 0 without an end, and the chance 1 at every age. `limits_are_two`: these two are different, and no member is one of them.
* `line_least_iff` (Theorem 35, part 2): there is a best answer if and only if some member is no worse than both. `line_lowest_exists`: one of the members and the two is
  always the lowest. `line_none_of_limit`: one of the two that is better than every member leaves no best answer.
* `line_least_iff_power`: where every plotted chance is below 1 the power law alone matters.
* `exponential_least_iff` and `rayleigh_least_iff` are the same for these families by their own parameters.

**The fit in hand.** The one coordinate is `h = H P - H A`, the cumulative hazard between two ages `0 ≤ A < P` (`height`; the package takes the first start and the last
age); the members are all `h` above 0. `h = 0` is the power law (`at_zero`), and the sum of squares is smooth for all `h` (`line_squares_smooth`).

* `ends_bound` (Theorem 36, part 1): over an interval of `h`, which can begin at 0 and have no end, the chances lie between those at its two ends, and `S` is at least
  the sum of the squares of how far the plotted chances are outside. `line_parabola` (part 2): it is at least the number `pieceFloor` of a parabola below it.
* `line_fit_by_pieces` (part 3): intervals that cover all `h` above 0, each settled for the number `f` in one of these two ways: no member has an `S` below `f`.
* `line_fit_within`: a part around the fit is left out of the cover, on which the second derivative of `S` is not below 0. The fit is then as near to the best as its
  slope and `f` say.
* `line_best_by_pieces`: when there is a best answer, with a part `[u₀, u₁]` around the fit left out. Where that part begins at 0 the fit has to be no worse than the power
  law too; `bottom_below_power` shows that from the slope at the fit and the second derivative.
* `line_none_by_pieces`: that there is no best answer, with a part `(0, t]` beside the power law left out, in which `S` rises by its slope at 0 and a bound of its second
  derivative (`rises_from_power`).

**Taken as known:** that the number `m` is not above the second derivative of `S` over an interval (`hb`; the package works it out factor by factor). All of it is about
exact numbers. A bound on the rounding is not proven.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureWindowOne

open MeasureWindowSquares MeasureWindowCorners MeasureWindowCells

set_option linter.unusedSectionVars false

variable {ι : Type*} [Fintype ι]

/-! ## Members and limits -/

/-- The members, Weibulls with the shape `β`, by their chances at the points. -/
def line (a x : ι → ℝ) (b : ι → WithTop ℝ) (β : ℝ) : Set (ι → ℝ) := {F | ∃ α, 0 < α ∧ F = chances a x b α β}

/-- The power law with the members' own `β`, by its chances at the points. -/
noncomputable def powerAt (a x : ι → ℝ) (b : ι → WithTop ℝ) (β : ℝ) : ι → ℝ := fun i => powerLaw β (a i) (x i) (b i)

/-- The chance 1 at every age: every unit fails at once. -/
def atOnce (ι : Type*) : ι → ℝ := fun _ => 1

/-- A best answer with the shape held at `β`: no scale has a smaller sum of squares. -/
def IsBest (w p a x : ι → ℝ) (b : ι → WithTop ℝ) (β α : ℝ) : Prop := 0 < α ∧ ∀ α', 0 < α' → squares w p a x b α β ≤ squares w p a x b α' β

variable {w p a x : ι → ℝ} {b : ι → WithTop ℝ} {β : ℝ}

/-- **What the limits are, with the shape held.** The laws that members come as near to as one likes, by their chances at the points, are the members, the power law with
their `β`, and the chance 1 at every age. -/
theorem line_closure (hs : Points w p a x b) (hβ : 0 < β) : closure (line a x b β) = line a x b β ∪ {powerAt a x b β, atOnce ι} := by
  have h0 := hs.start
  have h1 := hs.after
  have h2 := hs.before
  refine Subset.antisymm (fun v hv => ?_) (union_subset subset_closure ?_)
  · have e : line a x b β = (fun α => chances a x b α β) '' Ioi 0 := by
      ext F
      exact ⟨by rintro ⟨α, h, rfl⟩; exact ⟨α, h, rfl⟩, by rintro ⟨α, h, rfl⟩; exact ⟨α, h, rfl⟩⟩
    rw [e, mem_closure_iff_clusterPt, ← map_principal] at hv
    obtain ⟨U, hU, t⟩ := mapClusterPt_iff_ultrafilter.mp hv
    have pα : ∀ᶠ α in U, (0 : ℝ) < α := le_principal_iff.mp hU
    have hp : ∀ᶠ α in U, (0 : ℝ) < α ∧ 0 < β := pα.mono fun α h => ⟨h, hβ⟩
    rcases ends (f := fun α => α) U pα with hα | ⟨α₀, p0, hα⟩ | hα
    · rw [tendsto_nhds_unique t (tendsto_pi_nhds.mpr fun i => tends_at_once (β := fun _ => β) hp (h0 i) (h1 i) (h2 i) hα tendsto_const_nhds hβ)]
      exact Or.inr (Or.inr rfl)
    · rw [tendsto_nhds_unique t (tendsto_pi_nhds.mpr fun i => tends_member (β := fun _ => β) hp (h0 i) (h1 i) (h2 i) hα tendsto_const_nhds p0 hβ)]
      exact Or.inl ⟨α₀, p0, rfl⟩
    · rw [tendsto_nhds_unique t (tendsto_pi_nhds.mpr fun i => tends_power (β := fun _ => β) hp (h0 i) (h1 i) (h2 i) hα tendsto_const_nhds hβ)]
      exact Or.inr (Or.inl rfl)
  · rintro L (rfl | rfl)
    · have hp : ∀ᶠ α : ℝ in atTop, 0 < α ∧ 0 < β := (eventually_gt_atTop 0).mono fun α h => ⟨h, hβ⟩
      exact mem_closure_of_tendsto (tendsto_pi_nhds.mpr fun i => tends_power (β := fun _ => β) hp (h0 i) (h1 i) (h2 i) tendsto_id tendsto_const_nhds hβ)
        (hp.mono fun α h => ⟨α, h.1, rfl⟩)
    · have hp : ∀ᶠ α : ℝ in 𝓝[>] 0, 0 < α ∧ 0 < β := eventually_mem_nhdsWithin.mono fun α h => ⟨h, hβ⟩
      exact mem_closure_of_tendsto (tendsto_pi_nhds.mpr fun i => tends_at_once (β := fun _ => β) hp (h0 i) (h1 i) (h2 i) (tendsto_id.mono_left nhdsWithin_le_nhds)
        tendsto_const_nhds hβ) (hp.mono fun α h => ⟨α, h.1, rfl⟩)

/-- The chance of every member is above that of the power law. -/
lemma power_lt_given {α a x : ℝ} {b : WithTop ℝ} (hα : 0 < α) (hβ : 0 < β) (ha : 0 ≤ a) (hx : a < x) (hb : (x : WithTop ℝ) < b) :
    powerLaw β a x b < given α β a x b := by
  induction b using WithTop.recTopCoe with
  | top => exact (given_mem hα hβ ha hx hb).1
  | coe b =>
    have hb := WithTop.coe_lt_coe.mp hb
    have hD := hazard_pos hα hβ ha hx
    have hE := hazard_pos hα hβ ha (hx.trans hb)
    have hDE : (x / α) ^ β - (a / α) ^ β < (b / α) ^ β - (a / α) ^ β :=
      sub_lt_sub_right (rpow_lt_rpow (div_nonneg (ha.trans hx.le) hα.le) ((div_lt_div_iff_of_pos_right hα).mpr hb) hβ) _
    have e : powerLaw β a x b = ((x / α) ^ β - (a / α) ^ β) / ((b / α) ^ β - (a / α) ^ β) := by
      rw [hazard_eq hα ha (ha.trans hx.le), hazard_eq hα ha (ha.trans (hx.trans hb).le), mul_div_mul_left _ _ (rpow_pos_of_pos hα _).ne']; rfl
    rw [e, given_coe]
    set D := (x / α) ^ β - (a / α) ^ β
    set E := (b / α) ^ β - (a / α) ^ β
    have k := strictConvexOn_exp.2 (mem_univ (-E)) (mem_univ 0) (neg_ne_zero.mpr hE.ne') (div_pos hD hE) (sub_pos.mpr ((div_lt_one hE).mpr hDE)) (add_sub_cancel _ _)
    have e' : (D / E) • -E + (1 - D / E) • (0 : ℝ) = -D := by simp only [smul_eq_mul]; field_simp; ring
    rw [e', smul_eq_mul, smul_eq_mul, exp_zero, mul_one] at k
    rw [lt_div_iff₀ (gone_pos hE), gone, gone]; linarith

/-- **The limits are exactly two:** the power law and the chance 1 at every age are different, and no member is one of them. -/
theorem limits_are_two [Nonempty ι] (hs : Points w p a x b) (hβ : 0 < β) :
    powerAt a x b β ≠ atOnce ι ∧ powerAt a x b β ∉ line a x b β ∧ atOnce ι ∉ line a x b β := by
  obtain ⟨i⟩ := ‹Nonempty ι›
  have k1 := fun {α : ℝ} (hα : 0 < α) => power_lt_given hα hβ (hs.start i) (hs.after i) (hs.before i)
  have k2 := fun {α : ℝ} (hα : 0 < α) => (given_mem hα hβ (hs.start i) (hs.after i) (hs.before i)).2
  refine ⟨fun h => ?_, ?_, ?_⟩
  · exact (((k1 one_pos).trans (k2 one_pos)).ne) (congrFun h i)
  · rintro ⟨α, hα, h⟩; exact (k1 hα).ne (congrFun h i)
  · rintro ⟨α, hα, h⟩; exact (k2 hα).ne' (congrFun h i)

/-! ## When there is a best answer -/

/-- **Of the members and the two limits together one is always the lowest.** -/
theorem line_lowest_exists (hs : Points w p a x b) (hβ : 0 < β) :
    ∃ L, (L ∈ line a x b β ∨ L = powerAt a x b β ∨ L = atOnce ι) ∧ ∀ L', (L' ∈ line a x b β ∨ L' = powerAt a x b β ∨ L' = atOnce ι) → off w p L ≤ off w p L' := by
  have sub : line a x b β ⊆ members a x b := by rintro _ ⟨α, hα, rfl⟩; exact ⟨α, β, hα, hβ, rfl⟩
  have cpt : IsCompact (closure (line a x b β)) := (closure_compact hs).of_isClosed_subset isClosed_closure (closure_mono sub)
  obtain ⟨v, hv, hmin⟩ := cpt.exists_isMinOn ⟨_, subset_closure ⟨1, one_pos, rfl⟩⟩ (off_continuous (w := w) (p := p)).continuousOn
  rw [line_closure hs hβ] at hv hmin
  exact ⟨v, hv, fun L' h => hmin h⟩

/-- No number that is not above the sum of squares of any member is above that of a limit. -/
lemma limits_too {f : ℝ} (hs : Points w p a x b) (hβ : 0 < β) (low : ∀ α, 0 < α → f ≤ squares w p a x b α β) :
    f ≤ off w p (powerAt a x b β) ∧ f ≤ off w p (atOnce ι) := by
  have cl : IsClosed {F | f ≤ off w p F} := isClosed_le continuous_const off_continuous
  have k := closure_minimal (s := line a x b β) (by rintro _ ⟨α, hα, rfl⟩; exact low α hα) cl
  rw [line_closure hs hβ] at k
  exact ⟨k (Or.inr (Or.inl rfl)), k (Or.inr (Or.inr rfl))⟩

/-- **Theorem 35, part 2.** With the shape held there is a best answer if and only if some member is no worse than the power law and than the chance 1 at every age. -/
theorem line_least_iff (hs : Points w p a x b) (hβ : 0 < β) :
    (∃ α, IsBest w p a x b β α) ↔ ∃ α, 0 < α ∧ squares w p a x b α β ≤ off w p (powerAt a x b β) ∧ squares w p a x b α β ≤ off w p (atOnce ι) := by
  constructor
  · rintro ⟨α, hα, h⟩; exact ⟨α, hα, limits_too hs hβ h⟩
  · rintro ⟨α, hα, h1, h2⟩
    obtain ⟨L, hL, low⟩ := line_lowest_exists (w := w) (p := p) hs hβ
    have low' : ∀ α', 0 < α' → off w p L ≤ squares w p a x b α' β := fun α' h' => low _ (Or.inl ⟨α', h', rfl⟩)
    rcases hL with ⟨α₀, h0, rfl⟩ | rfl | rfl
    · exact ⟨α₀, h0, low'⟩
    · exact ⟨α, hα, fun α' h' => h1.trans (low' α' h')⟩
    · exact ⟨α, hα, fun α' h' => h2.trans (low' α' h')⟩

/-- One of the two limits that is better than every member leaves no best answer. -/
theorem line_none_of_limit (hs : Points w p a x b) (hβ : 0 < β) {L : ι → ℝ} (hL : L = powerAt a x b β ∨ L = atOnce ι)
    (h : ∀ α, 0 < α → off w p L < squares w p a x b α β) : ¬∃ α, IsBest w p a x b β α := by
  rw [line_least_iff hs hβ]
  rintro ⟨α, hα, h1, h2⟩
  rcases hL with rfl | rfl
  · exact absurd h1 (not_le.mpr (h α hα))
  · exact absurd h2 (not_le.mpr (h α hα))

/-- Where every plotted chance is below 1 some member is no worse than the chance 1 at every age: one whose chances are all between the plotted ones and 1. -/
lemma at_once_beaten (hs : Points w p a x b) (hβ : 0 < β) (hp : ∀ i, p i < 1) : ∃ α, 0 < α ∧ squares w p a x b α β ≤ off w p (atOnce ι) := by
  have pos : ∀ᶠ α : ℝ in 𝓝[>] 0, 0 < α ∧ 0 < β := eventually_mem_nhdsWithin.mono fun α h => ⟨h, hβ⟩
  have t : ∀ i, ∀ᶠ α : ℝ in 𝓝[>] 0, p i ≤ given α β (a i) (x i) (b i) := fun i =>
    (tends_at_once (β := fun _ => β) pos (hs.start i) (hs.after i) (hs.before i) (tendsto_id.mono_left nhdsWithin_le_nhds) tendsto_const_nhds hβ).eventually
      (le_mem_nhds (hp i))
  obtain ⟨α, ⟨hα, _⟩, h⟩ := (pos.and (eventually_all.mpr t)).exists
  refine ⟨α, hα, Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hs.weight i).le⟩
  have k := (given_mem hα hβ (hs.start i) (hs.after i) (hs.before i)).2
  exact pow_le_pow_left₀ (sub_nonneg.mpr (h i)) (sub_le_sub_right k.le _) 2

/-- **With every plotted chance below 1** there is a best answer if and only if some member is no worse than the power law. -/
theorem line_least_iff_power (hs : Points w p a x b) (hβ : 0 < β) (hp : ∀ i, p i < 1) :
    (∃ α, IsBest w p a x b β α) ↔ ∃ α, 0 < α ∧ squares w p a x b α β ≤ off w p (powerAt a x b β) := by
  rw [line_least_iff hs hβ]
  constructor
  · rintro ⟨α, hα, h, _⟩; exact ⟨α, hα, h⟩
  · rintro ⟨α, hα, h⟩
    obtain ⟨α', hα', h'⟩ := at_once_beaten hs hβ hp
    rcases le_total (squares w p a x b α β) (squares w p a x b α' β) with k | k
    · exact ⟨α, hα, h, k.trans h'⟩
    · exact ⟨α', hα', k.trans h, h'⟩

/-! ## The sum of squares along `h` -/

section One

variable {A P h h' a x : ℝ} {b : WithTop ℝ}

/-- `(1 - exp (-t)) / t`, and 1 at 0. -/
noncomputable def mean (t : ℝ) : ℝ := dslope gone 0 t

lemma gone_eq (t : ℝ) : gone t = t * mean t := by
  have k := sub_smul_dslope gone 0 t
  rw [sub_zero, gone_zero, sub_zero, smul_eq_mul] at k
  exact k.symm

lemma mean_smooth : ContDiff ℝ 2 mean := by
  have k : AnalyticOnNhd ℝ gone univ := fun t _ => by unfold gone; fun_prop
  exact contDiff_iff_contDiffAt.mpr fun t => (k.dslope 0 t (mem_univ t)).contDiffAt

lemma mean_pos (t : ℝ) : 0 < mean t := by
  rcases lt_trichotomy t 0 with h | rfl | h
  · have k : gone t < 0 := by rw [gone, sub_neg]; exact one_lt_exp_iff.mpr (neg_pos.mpr h)
    rw [gone_eq] at k
    exact pos_of_mul_neg_right k h.le
  · have d : HasDerivAt gone 1 0 := (((hasDerivAt_id (0 : ℝ)).neg.exp).const_sub 1).congr_deriv (by simp)
    rw [mean, dslope_same, d.deriv]; exact one_pos
  · have k := gone_pos h
    rw [gone_eq] at k
    exact pos_of_mul_pos_right k h.le

lemma byShare_eq (E q : ℝ) : byShare E q = q * mean (E * q) / mean E := by
  have m := (mean_pos E).ne'
  rw [byShare]
  split_ifs with h
  · rw [h, zero_mul, mul_div_cancel_right₀ _ (mean_pos 0).ne']
  · rw [gone_eq, gone_eq]; field_simp

/-- The chance at `h = 0` is that of the power law. -/
lemma chance_zero (hβ : 0 < β) : chanceAt A P 0 β a x b = powerLaw β a x b := by
  induction b using WithTop.recTopCoe with
  | top => rw [chanceAt_top, zero_mul, gone_zero]; rfl
  | coe b => rw [chanceAt_real, zero_mul, byShare, ite_eq_left rfl, part_of_pos hβ]; rfl

lemma chance_line_smooth : ContDiff ℝ 2 fun h => chanceAt A P h β a x b := by
  induction b using WithTop.recTopCoe with
  | top => simp only [chanceAt_top, gone]; fun_prop
  | coe b =>
    simp only [chanceAt_real, byShare_eq]
    have k : ∀ c : ℝ, ContDiff ℝ 2 fun h => mean (h * c) := fun c => mean_smooth.comp (by fun_prop)
    refine ContDiff.div (contDiff_const.mul ?_) (k _) fun h => (mean_pos _).ne'
    simp only [mul_assoc]
    exact k _

/-- The chance rises with `h`. -/
lemma rises (hA : 0 ≤ A) (hP : A < P) (ha : 0 ≤ a) (hx : a < x) (hb : (x : WithTop ℝ) < b) (hβ : 0 < β) (h0 : 0 ≤ h) (hh : h ≤ h') :
    chanceAt A P h β a x b ≤ chanceAt A P h' β a x b := by
  induction b using WithTop.recTopCoe with
  | top => exact gone_mono (mul_le_mul_of_nonneg_right hh (rho_pos hA hP hβ ha hx).le)
  | coe b =>
    have hb := WithTop.coe_lt_coe.mp hb
    have r := (rho_pos hA hP hβ ha (hx.trans hb)).le
    have q := part_mem ha hx hb.le hβ
    exact byShare_mono_left (mul_nonneg h0 r) (mul_le_mul_of_nonneg_right hh r) ⟨q.1.le, q.2⟩

end One

variable {A P f : ℝ}

/-- **At `h = 0` is the power law.** -/
theorem at_zero (hβ : 0 < β) : squaresAt w p a x b A P 0 β = off w p (powerAt a x b β) :=
  Finset.sum_congr rfl fun i _ => by rw [chance_zero hβ, powerAt]

/-- **The sum of squares is twice continuously differentiable in `h`**, at 0 too. -/
theorem line_squares_smooth : ContDiff ℝ 2 fun h => squaresAt w p a x b A P h β :=
  ContDiff.sum fun _ _ => contDiff_const.mul ((chance_line_smooth.sub contDiff_const).pow 2)

lemma slope_at (h : ℝ) : HasDerivAt (fun h => squaresAt w p a x b A P h β) (slopeH (squaresAt w p a x b A P) h β) h :=
  ((line_squares_smooth.differentiable two_ne_zero) h).hasDerivAt

lemma bend_at (h : ℝ) : HasDerivAt (fun h => slopeH (squaresAt w p a x b A P) h β) (bendHH (squaresAt w p a x b A P) h β) h := by
  have k : ContDiff ℝ 1 (deriv fun h => squaresAt w p a x b A P h β) := (line_squares_smooth (w := w) (p := p) (a := a) (x := x) (b := b) (A := A) (P := P) (β := β)).deriv'
  exact ((k.differentiable one_ne_zero) h).hasDerivAt

/-- Taylor's formula with a bound `m` of the second derivative between the two points. -/
lemma taylor_low {c θ m : ℝ} (hb : ∀ h ∈ uIcc c θ, m ≤ bendHH (squaresAt w p a x b A P) h β) :
    squaresAt w p a x b A P c β + slopeH (squaresAt w p a x b A P) c β * (θ - c) + m / 2 * (θ - c) ^ 2 ≤ squaresAt w p a x b A P θ β := by
  have l : ∀ t : ℝ, HasDerivAt (fun t => c + t * (θ - c)) (θ - c) t := fun t => by simpa using ((hasDerivAt_id t).mul_const (θ - c)).const_add c
  have on : ∀ t ∈ Icc (0 : ℝ) 1, c + t * (θ - c) ∈ uIcc c θ := fun t ht => by
    rw [← segment_eq_uIcc, segment_eq_image']; exact ⟨t, ht, rfl⟩
  have k := line_low (g := fun t => squaresAt w p a x b A P (c + t * (θ - c)) β) (g1 := fun t => slopeH (squaresAt w p a x b A P) (c + t * (θ - c)) β * (θ - c))
    (g2 := fun t => bendHH (squaresAt w p a x b A P) (c + t * (θ - c)) β * (θ - c) * (θ - c)) (m := m * (θ - c) ^ 2)
    (fun t _ => (slope_at _).comp t (l t)) (fun t _ => ((bend_at _).comp t (l t)).mul_const _)
    fun t ht => by have := mul_le_mul_of_nonneg_right (hb _ (on t ht)) (sq_nonneg (θ - c)); linarith
  simp only [zero_mul, add_zero, one_mul, add_sub_cancel] at k
  linarith

/-! ## Intervals that are settled -/

/-- An interval of `h` from `h0`, which can be 0, to `h1`, which can be infinite. -/
structure Piece where
  h0 : ℝ
  h1 : WithTop ℝ

/-- The interval holds `h`. -/
def Piece.Holds (I : Piece) (h : ℝ) : Prop := I.h0 ≤ h ∧ (h : WithTop ℝ) ≤ I.h1

/-- The chance at the lower end of the interval, that of the power law where it is 0. -/
noncomputable def lowEnd (A P β : ℝ) (I : Piece) (a x : ℝ) (b : WithTop ℝ) : ℝ := chanceAt A P I.h0 β a x b

/-- The chance at the upper end, 1 where it is infinite. -/
noncomputable def highEnd (A P β : ℝ) (I : Piece) (a x : ℝ) (b : WithTop ℝ) : ℝ :=
  match I.h1 with
  | ⊤ => 1
  | (h : ℝ) => chanceAt A P h β a x b

/-- **Theorem 36, part 1, with the shape held.** Over an interval of `h` each chance lies between its numbers at the two ends, and the sum of squares is at least that of how
far the plotted chances are outside them. -/
theorem ends_bound {I : Piece} {h : ℝ} (hs : Points w p a x b) (hβ : 0 < β) (hA : 0 ≤ A) (hP : A < P) (h0 : 0 ≤ I.h0) (hh : 0 < h) (hI : I.Holds h) :
    rangeBound w p (fun i => lowEnd A P β I (a i) (x i) (b i)) (fun i => highEnd A P β I (a i) (x i) (b i)) ≤ squaresAt w p a x b A P h β := by
  refine range_bound hs.weight (F := fun i => chanceAt A P h β (a i) (x i) (b i)) fun i => ⟨rises hA hP (hs.start i) (hs.after i) (hs.before i) hβ h0 hI.1, ?_⟩
  obtain ⟨u, v⟩ := I
  induction v using WithTop.recTopCoe with
  | top =>
    change _ ≤ (1 : ℝ)
    obtain ⟨α, hα, rfl⟩ := height_onto hA hP hh hβ
    rw [← given_by_height hA hP hα hβ (hs.start i) (hs.after i) (hs.before i)]
    exact (given_mem hα hβ (hs.start i) (hs.after i) (hs.before i)).2.le
  | coe v => exact rises hA hP (hs.start i) (hs.after i) (hs.before i) hβ hh.le (WithTop.coe_le_coe.mp hI.2)

/-- The number below the parabola: from the value `s` and the slope `g` at one point, a number `m` that is not above the second derivative, and the most `d` that a point
is away: `s - |g| d - m⁻ d ^ 2 / 2`. -/
noncomputable def pieceFloor (s g m d : ℝ) : ℝ := s - |g| * d - 1 / 2 * max (-m) 0 * d ^ 2

/-- It is the number `boxFloor` of a rectangle whose other side is 0. -/
lemma pieceFloor_eq (s g g' m m' B d : ℝ) : boxFloor s g g' m m' B d 0 = pieceFloor s g m d := by simp [boxFloor, pieceFloor]

/-- **Theorem 36, part 2, with the shape held.** `c` is a point of the interval `I`, its middle or another one, from which no point of it is further than `d`, and `m` a
number that is not above the second derivative of `S` in `I`; that the package's number is not is a hypothesis here. -/
theorem line_parabola {I : Piece} {c d m h : ℝ} (hc : I.Holds c) (hd : ∀ h, I.Holds h → |h - c| ≤ d)
    (hb : ∀ h, I.Holds h → m ≤ bendHH (squaresAt w p a x b A P) h β) (hI : I.Holds h) :
    pieceFloor (squaresAt w p a x b A P c β) (slopeH (squaresAt w p a x b A P) c β) m d ≤ squaresAt w p a x b A P h β := by
  have k := taylor_low (w := w) (p := p) (a := a) (x := x) (b := b) (A := A) (P := P) (β := β) (c := c) (θ := h) (m := m) fun t ht => hb t ?_
  · refine le_trans ?_ k
    have e := hd h hI
    have d0 := (abs_nonneg _).trans e
    have k1 : -(|slopeH (squaresAt w p a x b A P) c β| * d) ≤ slopeH (squaresAt w p a x b A P) c β * (h - c) := by
      refine (neg_le_neg (mul_le_mul_of_nonneg_left e (abs_nonneg _))).trans ?_
      rw [← abs_mul]; exact neg_abs_le _
    have k2 : (h - c) ^ 2 ≤ d ^ 2 := by rw [← sq_abs (h - c)]; exact pow_le_pow_left₀ (abs_nonneg _) e 2
    have k3 : -(max (-m) 0 * d ^ 2) ≤ m * (h - c) ^ 2 := by
      have := mul_le_mul_of_nonneg_left k2 (le_max_right (-m) 0)
      have := mul_le_mul_of_nonneg_right (le_max_left (-m) 0) (sq_nonneg (h - c))
      linarith
    rw [pieceFloor]; linarith
  · rcases le_total c h with e | e
    · rw [uIcc_of_le e] at ht
      exact ⟨hc.1.trans ht.1, (WithTop.coe_le_coe.mpr ht.2).trans hI.2⟩
    · rw [uIcc_of_ge e] at ht
      exact ⟨hI.1.trans ht.1, (WithTop.coe_le_coe.mpr ht.2).trans hc.2⟩

/-- An interval of `h` is settled for the number `f` in one of two ways.

* `range` (part 1): the plotted chances are outside the chances at its two ends by as much as gives `f` or more;
* `parabola` (part 2): the number below the parabola is `f` or more. The bound `m` of the second derivative is taken as known. -/
inductive PieceSettled (w p a x : ι → ℝ) (b : ι → WithTop ℝ) (A P β f : ℝ) (I : Piece) : Prop
  | range (hf : f ≤ rangeBound w p (fun i => lowEnd A P β I (a i) (x i) (b i)) fun i => highEnd A P β I (a i) (x i) (b i)) : PieceSettled w p a x b A P β f I
  | parabola {c d m : ℝ} (hc : I.Holds c) (hd : ∀ h, I.Holds h → |h - c| ≤ d) (hb : ∀ h, I.Holds h → m ≤ bendHH (squaresAt w p a x b A P) h β)
      (hf : f ≤ pieceFloor (squaresAt w p a x b A P c β) (slopeH (squaresAt w p a x b A P) c β) m d) : PieceSettled w p a x b A P β f I

/-- No member in a settled interval has a sum of squares below its number. -/
theorem line_piece_bound {I : Piece} {h : ℝ} (hs : Points w p a x b) (hβ : 0 < β) (hA : 0 ≤ A) (hP : A < P) (h0 : 0 ≤ I.h0) (hS : PieceSettled w p a x b A P β f I)
    (hh : 0 < h) (hI : I.Holds h) : f ≤ squaresAt w p a x b A P h β := by
  cases hS with
  | range hf => exact hf.trans (ends_bound hs hβ hA hP h0 hh hI)
  | parabola hc hd hb hf => exact hf.trans (line_parabola hc hd hb hI)

/-! ## The cover -/

variable {κ : Type*} {piece : κ → Piece}

/-- **Theorem 36, part 3, with the shape held.** The intervals cover all `h` above 0, and each is settled for the number `f`. Then no member has a sum of squares below
`f`. -/
theorem line_fit_by_pieces (hs : Points w p a x b) (hβ : 0 < β) (hA : 0 ≤ A) (hP : A < P) (sides : ∀ k, 0 ≤ (piece k).h0)
    (settled : ∀ k, PieceSettled w p a x b A P β f (piece k)) (cover : ∀ h, 0 < h → ∃ k, (piece k).Holds h) : ∀ α, 0 < α → f ≤ squares w p a x b α β := fun α hα => by
  have hh := height_pos hA hP hα hβ
  obtain ⟨k, hk⟩ := cover _ hh
  rw [squares_by_height hs hA hP hα hβ]
  exact line_piece_bound hs hβ hA hP (sides k) (settled k) hh hk

/-- **How far a fit can be from the best.** `α₀` is the fit and `c` its `h`. The part of `h` no further than `d` from `c` is left out of the cover, and there (from 0 on)
the second derivative of `S` is not below 0; that is taken as known. Every other `h` is in one of the intervals, which are settled for `f`. With `ε` at least the slope at
the fit times `d`, and `S` at the fit at most `f + ε`, no member has an `S` that is more than `ε` below that of the fit. -/
theorem line_fit_within {α₀ d ε : ℝ} (hs : Points w p a x b) (hβ : 0 < β) (hA : 0 ≤ A) (hP : A < P) (hα₀ : 0 < α₀)
    (bowl : ∀ h, 0 ≤ h → |h - height A P α₀ β| ≤ d → 0 ≤ bendHH (squaresAt w p a x b A P) h β)
    (level : |slopeH (squaresAt w p a x b A P) (height A P α₀ β) β| * d ≤ ε) (hf : squares w p a x b α₀ β ≤ f + ε) (sides : ∀ k, 0 ≤ (piece k).h0)
    (settled : ∀ k, PieceSettled w p a x b A P β f (piece k)) (cover : ∀ h, 0 < h → |h - height A P α₀ β| ≤ d ∨ ∃ k, (piece k).Holds h) :
    ∀ α, 0 < α → squares w p a x b α₀ β ≤ squares w p a x b α β + ε := fun α hα => by
  have hc := height_pos hA hP hα₀ hβ
  have hh := height_pos hA hP hα hβ
  rcases cover _ hh with k | ⟨k, hk⟩
  · rw [squares_by_height hs hA hP hα hβ, squares_by_height hs hA hP hα₀ hβ]
    set c := height A P α₀ β
    set h := height A P α β
    have t := taylor_low (w := w) (p := p) (a := a) (x := x) (b := b) (A := A) (P := P) (β := β) (c := c) (θ := h) (m := 0) fun t ht => bowl t ?_ ?_
    · have k1 := mul_le_mul_of_nonneg_left k (abs_nonneg (slopeH (squaresAt w p a x b A P) c β))
      have k2 := neg_abs_le (slopeH (squaresAt w p a x b A P) c β * (h - c))
      rw [abs_mul] at k2
      linarith
    · exact (le_min hc.le hh.le).trans ht.1
    · exact (abs_sub_left_of_mem_uIcc ht).trans k
  · rw [squares_by_height hs hA hP hα hβ]
    linarith [line_piece_bound hs hβ hA hP (sides k) (settled k) hh hk]

/-- **A best answer, by a cover.** The intervals are settled for `f`, and every `h` above 0 is in one of them or in the part `[u₀, u₁]` left out. That part holds the `h` of
a member `α₀` with a sum of squares of at most `f`. It begins above 0; or else that member is no worse than the power law, which is what is at 0. Then there is a best
answer. -/
theorem line_best_by_pieces {α₀ u₀ u₁ : ℝ} (hs : Points w p a x b) (hβ : 0 < β) (hA : 0 ≤ A) (hP : A < P) (hα₀ : 0 < α₀) (hin : height A P α₀ β ∈ Icc u₀ u₁)
    (hu : 0 < u₀ ∨ u₀ = 0 ∧ squares w p a x b α₀ β ≤ off w p (powerAt a x b β)) (hf : squares w p a x b α₀ β ≤ f) (sides : ∀ k, 0 ≤ (piece k).h0)
    (settled : ∀ k, PieceSettled w p a x b A P β f (piece k)) (cover : ∀ h, 0 < h → h ∈ Icc u₀ u₁ ∨ ∃ k, (piece k).Holds h) : ∃ α, IsBest w p a x b β α := by
  obtain ⟨c, hc, hmin⟩ := isCompact_Icc.exists_isMinOn ⟨_, hin⟩
    (line_squares_smooth (w := w) (p := p) (a := a) (x := x) (b := b) (A := A) (P := P) (β := β)).continuous.continuousOn
  have all : ∀ α, 0 < α → squaresAt w p a x b A P c β ≤ squares w p a x b α β := fun α hα => by
    have hh := height_pos hA hP hα hβ
    rw [squares_by_height hs hA hP hα hβ]
    rcases cover _ hh with k | ⟨k, hk⟩
    · exact hmin k
    · refine ((hmin hin).trans ?_).trans (line_piece_bound hs hβ hA hP (sides k) (settled k) hh hk)
      change squaresAt w p a x b A P _ β ≤ f
      rwa [← squares_by_height hs hA hP hα₀ hβ]
  have c0 : 0 ≤ c := (hu.elim (fun h => h.le) fun h => h.1.ge).trans hc.1
  rcases c0.eq_or_lt with rfl | c0
  · refine ⟨α₀, hα₀, fun α hα => le_trans ?_ (all α hα)⟩
    rw [at_zero hβ]
    exact hu.elim (fun h => absurd hc.1 (not_le.mpr h)) fun h => h.2
  · obtain ⟨α, hα, rfl⟩ := height_onto hA hP c0 hβ
    exact ⟨α, hα, fun α' h' => by rw [squares_by_height hs hA hP hα hβ]; exact all α' h'⟩

/-- **A bowl that reaches down to the power law.** Where the second derivative of `S` is at least `m` from 0 to the `h` of a member, and the slope there is at most `m h / 2`,
the member is no worse than the power law. -/
theorem bottom_below_power {α₀ m : ℝ} (hs : Points w p a x b) (hβ : 0 < β) (hA : 0 ≤ A) (hP : A < P) (hα₀ : 0 < α₀)
    (hb : ∀ h ∈ Icc 0 (height A P α₀ β), m ≤ bendHH (squaresAt w p a x b A P) h β)
    (level : slopeH (squaresAt w p a x b A P) (height A P α₀ β) β ≤ m * height A P α₀ β / 2) : squares w p a x b α₀ β ≤ off w p (powerAt a x b β) := by
  have hc := height_pos hA hP hα₀ hβ
  rw [squares_by_height hs hA hP hα₀ hβ, ← at_zero (A := A) (P := P) hβ]
  set c := height A P α₀ β
  have t := taylor_low (w := w) (p := p) (a := a) (x := x) (b := b) (A := A) (P := P) (β := β) (c := c) (θ := 0) (m := m) fun t ht => hb t (by rwa [uIcc_of_ge hc.le] at ht)
  have k := mul_le_mul_of_nonneg_right level hc.le
  linarith

/-- **Beside the power law.** `S` has a slope of at least 0 at `h = 0`, and a second derivative of at least `m` up to `t`, with the slope plus `m t / 2` above 0. Then every
member with an `h` up to `t` has a sum of squares above that of the power law. -/
theorem rises_from_power {t m h : ℝ} (hβ : 0 < β) (hb : ∀ h ∈ Icc 0 t, m ≤ bendHH (squaresAt w p a x b A P) h β) (up : 0 ≤ slopeH (squaresAt w p a x b A P) 0 β)
    (up' : 0 < slopeH (squaresAt w p a x b A P) 0 β + m * t / 2) (hh : 0 < h) (ht : h ≤ t) : off w p (powerAt a x b β) < squaresAt w p a x b A P h β := by
  rw [← at_zero (A := A) (P := P) hβ]
  have k := taylor_low (w := w) (p := p) (a := a) (x := x) (b := b) (A := A) (P := P) (β := β) (c := 0) (θ := h) (m := m) fun u hu => hb u (by
    rw [uIcc_of_le hh.le] at hu; exact ⟨hu.1, hu.2.trans ht⟩)
  set g := slopeH (squaresAt w p a x b A P) 0 β
  have pos : 0 < g + m * h / 2 := by
    rcases le_or_gt 0 m with hm | hm
    · rcases up.eq_or_lt with h0 | h0
      · rw [← h0, zero_add] at up' ⊢
        have m0 : 0 < m := hm.lt_of_ne fun e => by rw [← e] at up'; linarith
        positivity
      · positivity
    · have := mul_le_mul_of_nonpos_left ht hm.le
      linarith
  have := mul_pos hh pos
  rw [sub_zero] at k
  linarith

/-- **No best answer, by a cover.** The intervals are settled for a number `f` above the sum of squares of the power law, and every `h` above `t` is in one of them. Up to `t`
the sum of squares rises from the power law, as above. Then there is no best answer. -/
theorem line_none_by_pieces {t m : ℝ} (hs : Points w p a x b) (hβ : 0 < β) (hA : 0 ≤ A) (hP : A < P) (hf : off w p (powerAt a x b β) < f)
    (hb : ∀ h ∈ Icc 0 t, m ≤ bendHH (squaresAt w p a x b A P) h β) (up : 0 ≤ slopeH (squaresAt w p a x b A P) 0 β)
    (up' : 0 < slopeH (squaresAt w p a x b A P) 0 β + m * t / 2) (sides : ∀ k, 0 ≤ (piece k).h0) (settled : ∀ k, PieceSettled w p a x b A P β f (piece k))
    (cover : ∀ h, 0 < h → h ≤ t ∨ ∃ k, (piece k).Holds h) : ¬∃ α, IsBest w p a x b β α :=
  line_none_of_limit hs hβ (Or.inl rfl) fun α hα => by
    have hh := height_pos hA hP hα hβ
    rw [squares_by_height hs hA hP hα hβ]
    rcases cover _ hh with k | ⟨k, hk⟩
    · exact rises_from_power hβ hb up up' hh k
    · exact hf.trans_le (line_piece_bound hs hβ hA hP (sides k) (settled k) hh hk)

/-! ## The Exponential and the Rayleigh by their own parameters -/

/-- An Exponential's chance of failure by the age `x`, with the rate `r`. -/
noncomputable def exponential (r x : ℝ) : ℝ := 1 - exp (-(r * x))

/-- A Rayleigh's chance of failure by the age `x`, with the scale `s`. -/
noncomputable def rayleigh (s x : ℝ) : ℝ := 1 - exp (-((x / s) ^ 2 / 2))

/-- The chance by the end of a window: 1 for a window without an end. -/
noncomputable def byEnd (F : ℝ → ℝ) : WithTop ℝ → ℝ
  | ⊤ => 1
  | (b : ℝ) => F b

/-- The sum of squares of a law `F`, by its chances `(F (x i) - F (a i)) / (F (b i) - F (a i))` given the windows. -/
noncomputable def lawSquares (w p a x : ι → ℝ) (b : ι → WithTop ℝ) (F : ℝ → ℝ) : ℝ :=
  ∑ i, w i * ((F (x i) - F (a i)) / (byEnd F (b i) - F (a i)) - p i) ^ 2

/-- The Exponential is the Weibull with `β = 1` and `α = 1 / r`. -/
theorem exponential_eq (r : ℝ) : exponential r = weibull (1 / r) 1 := by
  funext x; rw [exponential, weibull, rpow_one, div_div_eq_mul_div, div_one, mul_comm]

/-- The Rayleigh is the Weibull with `β = 2` and `α = s √2`. -/
theorem rayleigh_eq (s : ℝ) : rayleigh s = weibull (s * √2) 2 := by
  funext x; rw [rayleigh, weibull, rpow_two, ← div_div, div_pow (x / s), sq_sqrt zero_le_two]

lemma weibull_law (α β : ℝ) : lawSquares w p a x b (weibull α β) = squares w p a x b α β := by
  refine Finset.sum_congr rfl fun i _ => ?_
  have e : byEnd (weibull α β) (b i) = weibullBy α β (b i) := by
    generalize b i = c
    induction c using WithTop.recTopCoe with
    | top => rfl
    | coe c => rfl
  rw [e, given]

/-- **The sums of squares agree, member for member**, so that all that is said of the Weibull with `β = 1` is said of the Exponential. -/
theorem exponential_squares (r : ℝ) : lawSquares w p a x b (exponential r) = squares w p a x b (1 / r) 1 := by rw [exponential_eq, weibull_law]

/-- **The sums of squares agree, member for member**, for the Rayleigh and the Weibull with `β = 2`. -/
theorem rayleigh_squares (s : ℝ) : lawSquares w p a x b (rayleigh s) = squares w p a x b (s * √2) 2 := by rw [rayleigh_eq, weibull_law]

/-- The coordinate `h` of an Exponential is `r (P - A)`. -/
theorem exponential_height (A P r : ℝ) : height A P (1 / r) 1 = r * (P - A) := by
  rw [height, rpow_one, rpow_one, div_div_eq_mul_div, div_div_eq_mul_div]; ring

/-- The coordinate `h` of a Rayleigh is `(P ^ 2 - A ^ 2) / (2 s ^ 2)`. -/
theorem rayleigh_height (A P s : ℝ) : height A P (s * √2) 2 = (P ^ 2 - A ^ 2) / (2 * s ^ 2) := by
  rw [height, rpow_two, rpow_two, div_pow, div_pow, mul_pow, sq_sqrt zero_le_two, ← sub_div, mul_comm (s ^ 2)]

/-- The limit of the Exponentials beside the chance 1: a chance that rises evenly over the window, `(x - a) / (b - a)`, and 0 without an end. -/
theorem power_one (a x : ℝ) (b : WithTop ℝ) : powerLaw 1 a x b = match b with
    | ⊤ => 0
    | (b : ℝ) => (x - a) / (b - a) := by
  induction b using WithTop.recTopCoe with
  | top => rfl
  | coe b => simp only [powerLaw, rpow_one]

/-- The limit of the Rayleighs beside the chance 1: a chance that rises as the square of the age, `(x ^ 2 - a ^ 2) / (b ^ 2 - a ^ 2)`, and 0 without an end. -/
theorem power_two (a x : ℝ) (b : WithTop ℝ) : powerLaw 2 a x b = match b with
    | ⊤ => 0
    | (b : ℝ) => (x ^ 2 - a ^ 2) / (b ^ 2 - a ^ 2) := by
  induction b using WithTop.recTopCoe with
  | top => rfl
  | coe b => simp only [powerLaw, rpow_two]

/-- The rate `r` is a best answer if and only if the Weibull with `α = 1 / r` is one of those with `β = 1`. -/
theorem exponential_best {r : ℝ} (hr : 0 < r) :
    (∀ r', 0 < r' → lawSquares w p a x b (exponential r) ≤ lawSquares w p a x b (exponential r')) ↔ IsBest w p a x b 1 (1 / r) := by
  simp only [exponential_squares]
  refine ⟨fun h => ⟨one_div_pos.mpr hr, fun α hα => ?_⟩, fun h r' hr' => h.2 _ (one_div_pos.mpr hr')⟩
  have k := h (1 / α) (one_div_pos.mpr hα)
  rwa [one_div_one_div] at k

/-- The scale `s` is a best answer if and only if the Weibull with `α = s √2` is one of those with `β = 2`. -/
theorem rayleigh_best {s : ℝ} (hs : 0 < s) :
    (∀ s', 0 < s' → lawSquares w p a x b (rayleigh s) ≤ lawSquares w p a x b (rayleigh s')) ↔ IsBest w p a x b 2 (s * √2) := by
  have r2 : 0 < √2 := sqrt_pos.mpr two_pos
  simp only [rayleigh_squares]
  refine ⟨fun h => ⟨mul_pos hs r2, fun α hα => ?_⟩, fun h s' hs' => h.2 _ (mul_pos hs' r2)⟩
  have k := h (α / √2) (div_pos hα r2)
  rwa [div_mul_cancel₀ _ r2.ne'] at k

/-- **Theorem 35, part 2, for the Exponential.** There is a best rate if and only if some rate is no worse than the chance that rises evenly over the window, and than the
chance 1 at every age. -/
theorem exponential_least_iff (hs : Points w p a x b) :
    (∃ r, 0 < r ∧ ∀ r', 0 < r' → lawSquares w p a x b (exponential r) ≤ lawSquares w p a x b (exponential r')) ↔
      ∃ r, 0 < r ∧ lawSquares w p a x b (exponential r) ≤ off w p (powerAt a x b 1) ∧ lawSquares w p a x b (exponential r) ≤ off w p (atOnce ι) := by
  have k := line_least_iff hs one_pos
  constructor
  · rintro ⟨r, hr, h⟩
    obtain ⟨α, hα, h'⟩ := k.mp ⟨_, (exponential_best hr).mp h⟩
    exact ⟨1 / α, one_div_pos.mpr hα, by rwa [exponential_squares, one_div_one_div]⟩
  · rintro ⟨r, hr, h⟩
    rw [exponential_squares] at h
    obtain ⟨α, h'⟩ := k.mpr ⟨_, one_div_pos.mpr hr, h⟩
    exact ⟨1 / α, one_div_pos.mpr h'.1, (exponential_best (one_div_pos.mpr h'.1)).mpr (by rwa [one_div_one_div])⟩

/-- **Theorem 35, part 2, for the Rayleigh.** There is a best scale if and only if some scale is no worse than the chance that rises as the square of the age over the
window, and than the chance 1 at every age. -/
theorem rayleigh_least_iff (hs : Points w p a x b) :
    (∃ s, 0 < s ∧ ∀ s', 0 < s' → lawSquares w p a x b (rayleigh s) ≤ lawSquares w p a x b (rayleigh s')) ↔
      ∃ s, 0 < s ∧ lawSquares w p a x b (rayleigh s) ≤ off w p (powerAt a x b 2) ∧ lawSquares w p a x b (rayleigh s) ≤ off w p (atOnce ι) := by
  have k := line_least_iff hs two_pos
  have r2 : 0 < √2 := sqrt_pos.mpr two_pos
  constructor
  · rintro ⟨s, h0, h⟩
    obtain ⟨α, hα, h'⟩ := k.mp ⟨_, (rayleigh_best h0).mp h⟩
    exact ⟨α / √2, div_pos hα r2, by rwa [rayleigh_squares, div_mul_cancel₀ _ r2.ne']⟩
  · rintro ⟨s, h0, h⟩
    rw [rayleigh_squares] at h
    obtain ⟨α, h'⟩ := k.mpr ⟨_, mul_pos h0 r2, h⟩
    exact ⟨α / √2, div_pos h'.1 r2, (rayleigh_best (div_pos h'.1 r2)).mpr (by rwa [div_mul_cancel₀ _ r2.ne'])⟩

end Surpyval.MeasureWindowOne

#print axioms Surpyval.MeasureWindowOne.line_closure
#print axioms Surpyval.MeasureWindowOne.limits_are_two
#print axioms Surpyval.MeasureWindowOne.line_lowest_exists
#print axioms Surpyval.MeasureWindowOne.line_least_iff
#print axioms Surpyval.MeasureWindowOne.line_none_of_limit
#print axioms Surpyval.MeasureWindowOne.line_least_iff_power
#print axioms Surpyval.MeasureWindowOne.at_zero
#print axioms Surpyval.MeasureWindowOne.line_squares_smooth
#print axioms Surpyval.MeasureWindowOne.ends_bound
#print axioms Surpyval.MeasureWindowOne.line_parabola
#print axioms Surpyval.MeasureWindowOne.line_fit_by_pieces
#print axioms Surpyval.MeasureWindowOne.line_fit_within
#print axioms Surpyval.MeasureWindowOne.line_best_by_pieces
#print axioms Surpyval.MeasureWindowOne.bottom_below_power
#print axioms Surpyval.MeasureWindowOne.rises_from_power
#print axioms Surpyval.MeasureWindowOne.line_none_by_pieces
#print axioms Surpyval.MeasureWindowOne.exponential_squares
#print axioms Surpyval.MeasureWindowOne.rayleigh_squares
#print axioms Surpyval.MeasureWindowOne.exponential_least_iff
#print axioms Surpyval.MeasureWindowOne.rayleigh_least_iff
