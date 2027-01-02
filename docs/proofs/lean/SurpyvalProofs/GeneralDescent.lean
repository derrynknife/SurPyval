import SurpyvalProofs.GeneralBest

/-!
# General lemmas: steps that arrive

Nothing here is a statement of a page. For any function `f` that is to be made *lowest* (a page's `-ℓ`):

* `steps_arrive`: any step `N` that never raises `f`, and lowers it by some fixed amount all around each place but the best one,
  arrives from every start with a compact part below it. (Newton with halving, a gradient with any matrix in front, one number
  at a time, EM.) `steps_arrive_of_cont` asks only that `f ∘ N` is continuous and lower at every place but the best one.
* `halving_falls`, `halving_arrives`: a direction `v x` that goes down, a first length, and halving until the fall is a share
  `c` of what the slope promises. Newton's direction is one such `v`; so is a gradient times any positive matrix.
* `newton_from_left`, `newton_from_right`: Newton's steps for the root of a slope that is convex or concave, from one side:
  they never pass the root, and arrive.
-/

open Set Filter Topology

namespace Surpyval.GeneralDescent

/-! ## Any step that falls -/

section Steps

variable {X : Type*} [TopologicalSpace X] {D : Set X} {f : X → ℝ} {N : X → X} {s x₀ : X}

/-- Steps that never raise `f` and lower it by a fixed amount around every place but `s` go to `s`. -/
theorem steps_arrive (hN : ∀ x ∈ D, N x ∈ D ∧ f (N x) ≤ f x)
    (hfall : ∀ x ∈ D, x ≠ s → ∃ d > 0, ∀ᶠ y in 𝓝 x, y ∈ D → f (N y) ≤ f y - d)
    (hx₀ : x₀ ∈ D) (hK : IsCompact {x | x ∈ D ∧ f x ≤ f x₀}) (hb : ∃ m, ∀ x ∈ D, m ≤ f x) :
    Tendsto (fun i => N^[i] x₀) atTop (𝓝 s) := by
  set x : ℕ → X := fun i => N^[i] x₀ with hx
  have next : ∀ i, x (i + 1) = N (x i) := fun i => Function.iterate_succ_apply' _ _ _
  have mem : ∀ i, x i ∈ D := fun i => by
    induction i with
    | zero => exact hx₀
    | succ i ih => rw [next]; exact (hN _ ih).1
  have anti : Antitone fun i => f (x i) := antitone_nat_of_succ_le fun i => by
    rw [next]; exact (hN _ (mem i)).2
  obtain ⟨m, hm⟩ := hb
  have hl := tendsto_atTop_ciInf anti ⟨m, by rintro _ ⟨i, rfl⟩; exact hm _ (mem i)⟩
  refine hK.tendsto_nhds_of_unique_mapClusterPt (Eventually.of_forall fun i => ⟨mem i, anti (Nat.zero_le i)⟩) fun y hy hc => ?_
  by_contra hne
  obtain ⟨d, hd0, hev⟩ := hfall y hy.1 hne
  have often := (mapClusterPt_iff_frequently.1 hc) _ hev
  have small : ∀ᶠ i in atTop, f (x i) - f (x (i + 1)) < d := by
    have := hl.sub ((tendsto_add_atTop_iff_nat 1).2 hl)
    rw [sub_self] at this
    exact this.eventually (gt_mem_nhds hd0)
  obtain ⟨i, h1, h2⟩ := (often.and_eventually small).exists
  rw [next] at h2
  have h1 := h1 (mem i)
  linarith

/-- The same when `f` and `f` after the step are continuous: it is enough that every step from another place than `s` goes
down. -/
theorem steps_arrive_of_cont (hN : ∀ x ∈ D, N x ∈ D ∧ f (N x) ≤ f x) (hlt : ∀ x ∈ D, x ≠ s → f (N x) < f x)
    (hf : ContinuousOn f D) (hfN : ContinuousOn (f ∘ N) D)
    (hx₀ : x₀ ∈ D) (hK : IsCompact {x | x ∈ D ∧ f x ≤ f x₀}) (hb : ∃ m, ∀ x ∈ D, m ≤ f x) :
    Tendsto (fun i => N^[i] x₀) atTop (𝓝 s) := by
  refine steps_arrive hN (fun x hx hne => ?_) hx₀ hK hb
  have h0 := hlt x hx hne
  refine ⟨(f x - f (N x)) / 2, by linarith, ?_⟩
  have hc : ContinuousWithinAt (fun y => f y - (f ∘ N) y) D x := (hf x hx).sub (hfN x hx)
  have := hc.eventually (lt_mem_nhds (show (f x - f (N x)) / 2 < f x - (f ∘ N) x by simp only [Function.comp]; linarith))
  rw [eventually_nhdsWithin_iff] at this
  filter_upwards [this] with y hy hyD
  have := hy hyD
  simp only [Function.comp] at this; linarith

end Steps

/-! ## A direction down, with halving -/

section Halving

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The step of length `t` along `v` is taken: it stays in `D`, and `f` falls by the share `c` of what the slope promises. -/
def Enough (D : Set E) (f : E → ℝ) (g : E → E →L[ℝ] ℝ) (v : E → E) (c : ℝ) (x : E) (t : ℝ) : Prop :=
  x + t • v x ∈ D ∧ f (x + t • v x) ≤ f x + c * t * g x (v x)

open Classical in
/-- How often the first length is halved. -/
noncomputable def halvings (D : Set E) (f : E → ℝ) (g : E → E →L[ℝ] ℝ) (v : E → E) (c : ℝ) (first : E → ℝ) (x : E) : ℕ :=
  if h : ∃ i : ℕ, Enough D f g v c x (first x / 2 ^ i) then Nat.find h else 0

/-- One step: the first length, halved until the fall is enough. -/
noncomputable def halved (D : Set E) (f : E → ℝ) (g : E → E →L[ℝ] ℝ) (v : E → E) (c : ℝ) (first : E → ℝ) (x : E) : E :=
  x + (first x / 2 ^ halvings D f g v c first x) • v x

variable {D : Set E} {f : E → ℝ} {g : E → E →L[ℝ] ℝ} {v : E → E} {c : ℝ} {first : E → ℝ} {x s x₀ : E}

/-- Around a place where `v` goes down every short step is taken. -/
lemma short_steps (hD : IsOpen D) (hf : ∀ x ∈ D, HasFDerivAt f (g x) x) (hg : ContinuousOn g D) (hv : ContinuousOn v D)
    (hc1 : c < 1) (hx : x ∈ D) (hdown : g x (v x) < 0) :
    ∃ r > 0, ∀ᶠ y in 𝓝 x, y ∈ D ∧ ∀ t, 0 ≤ t → t ≤ r → Enough D f g v c y t := by
  have cv : ContinuousAt v x := hv.continuousAt (hD.mem_nhds hx)
  have cg : ContinuousAt g x := hg.continuousAt (hD.mem_nhds hx)
  let q : E × ℝ → E := fun z => z.1 + z.2 • v z.1
  have cv' : ContinuousAt (fun z : E × ℝ => v z.1) (x, 0) := ContinuousAt.comp (f := Prod.fst) (x := ((x, 0) : E × ℝ)) cv continuousAt_fst
  have cg' : ContinuousAt (fun z : E × ℝ => g z.1) (x, 0) := ContinuousAt.comp (f := Prod.fst) (x := ((x, 0) : E × ℝ)) cg continuousAt_fst
  have cq : ContinuousAt q (x, 0) := continuousAt_fst.add (continuousAt_snd.smul cv')
  have q0 : q (x, 0) = x := by simp [q]
  have cgq : ContinuousAt (fun z => g (q z)) (x, 0) :=
    ContinuousAt.comp (g := g) (f := q) (x := ((x, 0) : E × ℝ)) (by rw [q0]; exact cg) cq
  have down : ∀ᶠ z : E × ℝ in 𝓝 (x, 0), g (q z) (v z.1) < c * g z.1 (v z.1) := by
    refine (cgq.clm_apply cv').eventually_lt ((cg'.clm_apply cv').const_mul c) ?_
    dsimp only; rw [q0]; nlinarith
  have dom : ∀ᶠ z in 𝓝 ((x, 0) : E × ℝ), q z ∈ D := cq.eventually (by rw [q0]; exact hD.mem_nhds hx)
  rw [nhds_prod_eq] at down dom
  obtain ⟨pa, ha, pb, hb, hab⟩ := eventually_prod_iff.1 (down.and dom)
  obtain ⟨r, hr, hball⟩ := Metric.eventually_nhds_iff.1 hb
  refine ⟨r / 2, half_pos hr, (ha.and (hD.mem_nhds hx)).mono fun y hy => ⟨hy.2, fun t h0 htr => ?_⟩⟩
  have ok : ∀ u ∈ Icc 0 t, g (y + u • v y) (v y) < c * g y (v y) ∧ y + u • v y ∈ D := fun u hu =>
    hab hy.1 (hball (by rw [Real.dist_eq, sub_zero, abs_of_nonneg hu.1]; linarith [hu.2]))
  refine ⟨(ok t ⟨h0, le_rfl⟩).2, ?_⟩
  rcases h0.eq_or_lt with h0 | h0
  · rw [← h0]; simp
  have hd : ∀ u ∈ Icc 0 t, HasDerivAt (fun u : ℝ => f (y + u • v y)) (g (y + u • v y) (v y)) u := fun u hu => by
    have h1 : HasDerivAt (fun u : ℝ => y + u • v y) (v y) u := by
      simpa using ((hasDerivAt_id u).smul_const (v y)).const_add y
    exact (hf _ (ok u hu).2).comp_hasDerivAt u h1
  obtain ⟨u, hu, e⟩ := exists_hasDerivAt_eq_slope _ _ h0 (fun u hu => (hd u hu).continuousAt.continuousWithinAt)
    fun u hu => hd u ⟨hu.1.le, hu.2.le⟩
  have k := (ok u ⟨hu.1.le, hu.2.le⟩).1
  rw [e, div_lt_iff₀ (by linarith)] at k
  simp only [zero_smul, add_zero, sub_zero] at k
  nlinarith

/-- What a direction down with halving needs. -/
structure Halves (D : Set E) (f : E → ℝ) (g : E → E →L[ℝ] ℝ) (v : E → E) (c : ℝ) (first : E → ℝ) (s : E) : Prop where
  /-- the domain is open -/
  isOpen : IsOpen D
  /-- `g` is the slope of `f` -/
  slope : ∀ x ∈ D, HasFDerivAt f (g x) x
  cont : ContinuousOn g D
  dir : ContinuousOn v D
  /-- the share of the promised fall that is asked for -/
  share : 0 < c ∧ c < 1
  /-- `v` goes down at every place but `s` -/
  down : ∀ x ∈ D, x ≠ s → g x (v x) < 0
  /-- `s` is not left -/
  still : v s = 0
  /-- the first length is above 0, and not near 0 all around a place; it need not be continuous -/
  first_pos : ∀ x ∈ D, ∃ r > 0, ∀ᶠ y in 𝓝 x, y ∈ D → r ≤ first y

/-- The halving ends, and its step stays in the domain and goes down. -/
theorem halving_stops (h : Halves D f g v c first s) (hx : x ∈ D) :
    (∃ i : ℕ, Enough D f g v c x (first x / 2 ^ i)) ∧ halved D f g v c first x ∈ D ∧ f (halved D f g v c first x) ≤ f x := by
  classical
  have fp : 0 < first x := by
    obtain ⟨r, hr, hev⟩ := h.first_pos x hx; exact hr.trans_le (hev.self_of_nhds hx)
  have hdown : g x (v x) ≤ 0 := by
    by_cases he : x = s
    · rw [he, h.still, map_zero]
    · exact (h.down x hx he).le
  have hex : ∃ i : ℕ, Enough D f g v c x (first x / 2 ^ i) := by
    by_cases he : x = s
    · exact ⟨0, by subst he; simp [Enough, h.still, hx]⟩
    · obtain ⟨r, hr, hev⟩ := short_steps h.isOpen h.slope h.cont h.dir h.share.2 hx (h.down x hx he)
      obtain ⟨i, hi⟩ := pow_unbounded_of_one_lt (first x / r) (one_lt_two)
      refine ⟨i, hev.self_of_nhds.2 _ (by positivity) ?_⟩
      rw [div_le_iff₀ (by positivity)]
      rw [div_lt_iff₀ hr] at hi; linarith
  have hs := Nat.find_spec hex
  have e : halvings D f g v c first x = Nat.find hex := by rw [halvings, dite_eq_left hex]
  rw [← e] at hs
  refine ⟨hex, hs.1, hs.2.trans ?_⟩
  have : 0 < first x / 2 ^ halvings D f g v c first x := by positivity
  nlinarith [mul_nonneg (mul_nonneg h.share.1.le this.le) (neg_nonneg.2 hdown)]

/-- Around every place but `s`, a step brings `f` down by some fixed amount. -/
lemma halving_falls (h : Halves D f g v c first s) (hx : x ∈ D) (hne : x ≠ s) :
    ∃ d > 0, ∀ᶠ y in 𝓝 x, y ∈ D → f (halved D f g v c first y) ≤ f y - d := by
  classical
  have h0 := h.down x hx hne
  obtain ⟨r, hr, hev⟩ := short_steps h.isOpen h.slope h.cont h.dir h.share.2 hx h0
  obtain ⟨p, hp, hfirst⟩ := h.first_pos x hx
  have cgv : ContinuousAt (fun y => g y (v y)) x :=
    (h.cont.continuousAt (h.isOpen.mem_nhds hx)).clm_apply (h.dir.continuousAt (h.isOpen.mem_nhds hx))
  let l := min p (r / 2)
  have hl : 0 < l := lt_min hp (half_pos hr)
  have hc := h.share.1
  refine ⟨c * l * (-(g x (v x)) / 2), mul_pos (mul_pos hc hl) (by linarith), ?_⟩
  filter_upwards [hev, hfirst, cgv.eventually (gt_mem_nhds (show g x (v x) < g x (v x) / 2 by linarith))] with y hy hfy h2 hyD
  have hex := (halving_stops h hyD).1
  have e : halvings D f g v c first y = Nat.find hex := by rw [halvings, dite_eq_left hex]
  have hs := Nat.find_spec hex
  rw [← e] at hs
  have fp : 0 < first y := hp.trans_le (hfy hyD)
  have len : l ≤ first y / 2 ^ halvings D f g v c first y := by
    rcases Nat.eq_zero_or_pos (halvings D f g v c first y) with h1 | h1
    · rw [h1, pow_zero, div_one]; exact (min_le_left _ _).trans (hfy hyD)
    · obtain ⟨i, hi⟩ := Nat.exists_eq_succ_of_ne_zero h1.ne'
      have no := Nat.find_min hex (m := i) (by rw [← e, hi]; exact Nat.lt_succ_self i)
      have big : r < first y / 2 ^ i := by
        by_contra hle; exact no (hy.2 _ (by positivity) (not_lt.1 hle))
      rw [hi, pow_succ, ← div_div]
      exact (min_le_right _ _).trans (by linarith)
  have h3 := hs.2
  have h4 : l * (-(g x (v x)) / 2) ≤ first y / 2 ^ halvings D f g v c first y * -(g y (v y)) :=
    mul_le_mul len (by linarith) (by linarith) (by positivity)
  have h5 := mul_le_mul_of_nonneg_left h4 hc.le
  show f (y + _ • v y) ≤ _
  nlinarith

/-- **Steps down a direction, halved until the fall is enough, arrive** at `s`, from every start `x₀` with a compact part below
it. -/
theorem halving_arrives (h : Halves D f g v c first s) (hs : ∀ x ∈ D, f s ≤ f x) (hx₀ : x₀ ∈ D)
    (hK : IsCompact {x | x ∈ D ∧ f x ≤ f x₀}) : Tendsto (fun i => (halved D f g v c first)^[i] x₀) atTop (𝓝 s) :=
  steps_arrive (fun _ hx => (halving_stops h hx).2) (fun _ hx hne => halving_falls h hx hne) hx₀ hK ⟨f s, hs⟩

end Halving

/-! ## Newton's steps for a root, from one side -/

section OneSide

variable {G G' : ℝ → ℝ} {r x₀ : ℝ}

/-- `G` falls through its root `r` and is convex on the left of it (its slope `G'` rises): Newton's steps from the left of the
root rise, never pass it, and arrive. -/
theorem newton_from_left (hd : ∀ x ∈ Icc x₀ r, HasDerivAt G (G' x) x) (hneg : ∀ x ∈ Icc x₀ r, G' x < 0)
    (hconv : MonotoneOn G' (Icc x₀ r)) (hr : G r = 0) (hx₀ : x₀ ≤ r) :
    (∀ i, (fun x => x - G x / G' x)^[i] x₀ ∈ Icc x₀ r) ∧ Monotone (fun i => (fun x => x - G x / G' x)^[i] x₀) ∧
      Tendsto (fun i => (fun x => x - G x / G' x)^[i] x₀) atTop (𝓝 r) := by
  set N : ℝ → ℝ := fun x => x - G x / G' x with hN
  -- one step
  have pos : ∀ x ∈ Icc x₀ r, 0 ≤ G x := fun x hx => by
    rcases hx.2.eq_or_lt with he | hlt
    · rw [he, hr]
    obtain ⟨u, hu, e⟩ := exists_hasDerivAt_eq_slope G G' hlt
      (fun y hy => (hd y ⟨hx.1.trans hy.1, hy.2⟩).continuousAt.continuousWithinAt) fun y hy => hd y ⟨hx.1.trans hy.1.le, hy.2.le⟩
    have := hneg u ⟨hx.1.trans hu.1.le, hu.2.le⟩
    rw [e, hr, div_lt_iff₀ (by linarith)] at this; linarith
  have up : ∀ x ∈ Icc x₀ r, x ≤ N x := fun x hx => by
    have := div_nonpos_of_nonneg_of_nonpos (pos x hx) (hneg x hx).le
    simp only [hN]; linarith
  have stop : ∀ x ∈ Icc x₀ r, N x ≤ r := fun x hx => by
    rcases hx.2.eq_or_lt with he | hlt
    · simp only [hN]; rw [he, hr]; simp
    obtain ⟨u, hu, e⟩ := exists_hasDerivAt_eq_slope G G' hlt
      (fun y hy => (hd y ⟨hx.1.trans hy.1, hy.2⟩).continuousAt.continuousWithinAt) fun y hy => hd y ⟨hx.1.trans hy.1.le, hy.2.le⟩
    have h1 := hconv hx ⟨hx.1.trans hu.1.le, hu.2.le⟩ hu.1.le
    have h2 := hneg x hx
    rw [e, hr, le_div_iff₀ (by linarith)] at h1
    have : -(G x / G' x) ≤ r - x := by rw [neg_le, le_div_iff_of_neg h2]; linarith
    simp only [hN]; linarith
  have mem : ∀ i, N^[i] x₀ ∈ Icc x₀ r := fun i => by
    induction i with
    | zero => exact ⟨le_rfl, hx₀⟩
    | succ i ih => rw [Function.iterate_succ_apply']; exact ⟨ih.1.trans (up _ ih), stop _ ih⟩
  have mono : Monotone fun i => N^[i] x₀ := monotone_nat_of_le_succ fun i => by
    rw [Function.iterate_succ_apply']; exact up _ (mem i)
  refine ⟨mem, mono, ?_⟩
  have hl := tendsto_atTop_ciSup mono ⟨r, by rintro _ ⟨i, rfl⟩; exact (mem i).2⟩
  set l := ⨆ i, N^[i] x₀
  have hlm : l ∈ Icc x₀ r := isClosed_Icc.mem_of_tendsto hl (Eventually.of_forall mem)
  suffices l = r by rwa [this] at hl
  -- a step is at least `G x / -G' x₀`
  have big : ∀ i, G (N^[i] x₀) ≤ (N^[i + 1] x₀ - N^[i] x₀) * -(G' x₀) := fun i => by
    have hm := mem i
    have h1 := hconv ⟨le_rfl, hx₀⟩ hm hm.1
    have h2 := hneg _ hm
    have h3 := up _ hm
    rw [Function.iterate_succ_apply']
    set y := N^[i] x₀
    have e : (N y - y) * -(G' y) = G y := by
      have := div_mul_cancel₀ (G y) h2.ne
      simp only [hN]; linarith
    rw [← e]; exact mul_le_mul_of_nonneg_left (by linarith) (by linarith)
  have h1 : Tendsto (fun i => G (N^[i] x₀)) atTop (𝓝 (G l)) := (hd l hlm).continuousAt.tendsto.comp hl
  have h2 : Tendsto (fun i => (N^[i + 1] x₀ - N^[i] x₀) * -(G' x₀)) atTop (𝓝 0) := by
    simpa using (((tendsto_add_atTop_iff_nat 1).2 hl).sub hl).mul_const (-(G' x₀))
  have h3 : G l ≤ 0 := le_of_tendsto_of_tendsto' h1 h2 big
  by_contra hne
  have hlt := lt_of_le_of_ne hlm.2 hne
  obtain ⟨u, hu, e⟩ := exists_hasDerivAt_eq_slope G G' hlt
    (fun y hy => (hd y ⟨hlm.1.trans hy.1, hy.2⟩).continuousAt.continuousWithinAt) fun y hy => hd y ⟨hlm.1.trans hy.1.le, hy.2.le⟩
  have := hneg u ⟨hlm.1.trans hu.1.le, hu.2.le⟩
  rw [e, hr, div_lt_iff₀ (by linarith)] at this; linarith

/-- The same from the right: `G` falls through its root `r` and is concave on the right of it (its slope falls). Newton's steps
from the right of the root fall, never pass it, and arrive. (For a `G` that rises through its root take `-G`: the steps are the
same, as `-G / -G' = G / G'`.) -/
theorem newton_from_right (hd : ∀ x ∈ Icc r x₀, HasDerivAt G (G' x) x) (hneg : ∀ x ∈ Icc r x₀, G' x < 0)
    (hconc : AntitoneOn G' (Icc r x₀)) (hr : G r = 0) (hx₀ : r ≤ x₀) :
    (∀ i, (fun x => x - G x / G' x)^[i] x₀ ∈ Icc r x₀) ∧ Antitone (fun i => (fun x => x - G x / G' x)^[i] x₀) ∧
      Tendsto (fun i => (fun x => x - G x / G' x)^[i] x₀) atTop (𝓝 r) := by
  have flip : ∀ x, x ∈ Icc (-x₀) (-r) → -x ∈ Icc r x₀ := fun x hx => ⟨by linarith [hx.2], by linarith [hx.1]⟩
  have key := newton_from_left (G := fun x => -G (-x)) (G' := fun x => G' (-x)) (r := -r) (x₀ := -x₀)
    (fun x hx => by
      have h1 := (hd (-x) (flip x hx)).comp x (hasDerivAt_neg x)
      exact h1.neg.congr_deriv (by ring))
    (fun x hx => hneg _ (flip x hx))
    (fun x hx y hy hxy => hconc (flip y hy) (flip x hx) (neg_le_neg hxy)) (by simp [hr]) (neg_le_neg hx₀)
  have e : ∀ i, (fun x => x - -G (-x) / G' (-x))^[i] (-x₀) = -((fun x => x - G x / G' x)^[i] x₀) := fun i => by
    induction i with
    | zero => rfl
    | succ i ih => rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ih, neg_neg]; ring
  simp only [e] at key
  obtain ⟨a, b, d⟩ := key
  refine ⟨fun i => ⟨by linarith [(a i).2], by linarith [(a i).1]⟩, fun i j hij => neg_le_neg_iff.1 (b hij), ?_⟩
  simpa using d.neg

end OneSide

end Surpyval.GeneralDescent
