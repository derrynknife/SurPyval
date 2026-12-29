import SurpyvalProofs.MixtureHighestPeakHeight
import SurpyvalProofs.MixtureHighestPeakSlopes

/-!
# The bound of a box, worked out

For Theorem 7 of `docs/proofs/mixture_highest_peak.rst`: a box of the two parts and of the weight, and bound (b) of Theorem 5 on it, with the planes that touch at its middle and `μ` the mixture's own values there. It is above `ℓ` on the box, and next to a place it is as near to `ℓ` as one likes.
-/

open Set Filter Topology Real

namespace Surpyval.MixtureHighestPeakCells

open MixtureHighestPeakEqual MixtureHighestPeakHeight MixtureHighestPeakSlopes

variable {ι : Type*} [Fintype ι] {fd : ι → Bool} {y c : ι → ℝ}

/-- The middle of a part's box, in `(b, a)`, as `(b, c)`. -/
noncomputable def middle (B : Box) : ℝ × ℝ := ((B.b₀ + B.b₁) / 2, (B.a₀ + B.a₁) / 2 * ((B.b₀ + B.b₁) / 2))

/-- What a box has: `0 < b₀ ≤ b₁`, `a₀ ≤ a₁`. -/
def Legal (B : Box) : Prop := 0 < B.b₀ ∧ B.b₀ ≤ B.b₁ ∧ B.a₀ ≤ B.a₁

lemma middle_in {B : Box} (h : Legal B) : B.Has (middle B) := by
  obtain ⟨h0, h1, h2⟩ := h
  have : 0 ≤ (B.b₀ + B.b₁) / 2 := by linarith
  exact ⟨by simp only [middle]; linarith, by simp only [middle]; linarith, mul_le_mul_of_nonneg_right (by linarith) this, mul_le_mul_of_nonneg_right (by linarith) this⟩

lemma corner_in {B : Box} (h : Legal B) (s : Bool × Bool) : B.Has (B.corner s) := by
  obtain ⟨h0, h1, h2⟩ := h
  have h3 : 0 < B.b₁ := h0.trans_le h1
  obtain ⟨s, t⟩ := s
  cases s <;> cases t <;> simp only [Box.corner, Box.Has, ite_true, ite_false, Bool.false_eq_true] <;>
    exact ⟨by linarith, by linarith, by first | exact le_rfl | exact mul_le_mul_of_nonneg_right h2 (by linarith), by first | exact le_rfl | exact mul_le_mul_of_nonneg_right h2 (by linarith)⟩

/-- A box of the weight and of the two parts, and its places. -/
structure Cell where
  w₀ : ℝ
  w₁ : ℝ
  P : Box
  Q : Box

def Cell.Ok (C : Cell) : Prop := 0 ≤ C.w₀ ∧ C.w₀ ≤ C.w₁ ∧ C.w₁ ≤ 1 ∧ Legal C.P ∧ Legal C.Q
def Cell.pts (C : Cell) : Set Place := {x | C.w₀ ≤ x.1 ∧ x.1 ≤ C.w₁ ∧ C.P.Has x.2.1 ∧ C.Q.Has x.2.2}
noncomputable def Cell.mid (C : Cell) : Place := ((C.w₀ + C.w₁) / 2, middle C.P, middle C.Q)

/-- All sides, in `w`, `b` and `a`, are at most `δ`. -/
def Cell.Small (C : Cell) (δ : ℝ) : Prop := C.w₁ - C.w₀ ≤ δ ∧ (C.P.b₁ - C.P.b₀ ≤ δ ∧ C.P.a₁ - C.P.a₀ ≤ δ) ∧ C.Q.b₁ - C.Q.b₀ ≤ δ ∧ C.Q.a₁ - C.Q.a₀ ≤ δ

lemma mid_in {C : Cell} (h : C.Ok) : C.mid ∈ C.pts := ⟨by simp only [Cell.mid]; linarith [h.2.1], by simp only [Cell.mid]; linarith [h.2.1], middle_in h.2.2.2.1, middle_in h.2.2.2.2⟩

lemma pts_room {C : Cell} (h : C.Ok) {x : Place} (hx : x ∈ C.pts) : x ∈ Room := ⟨h.1.trans hx.1, hx.2.1.trans h.2.2.1, h.2.2.2.1.1.trans_le hx.2.2.1.1, h.2.2.2.2.1.trans_le hx.2.2.2.1⟩

/-- The plane that touches `h` at `p`. -/
noncomputable def plane (fd : Bool) (y : ℝ) (p : ℝ × ℝ) : ℝ × ℝ →ᵃ[ℝ] ℝ where
  toFun θ := hh fd y p + h1 fd y p (θ - p)
  linear := IsLinearMap.mk' (h1 fd y p) ⟨fun u v => by cases fd <;> simp only [h1, ite_true, ite_false, Bool.false_eq_true, Prod.fst_add, Prod.snd_add] <;> ring,
    fun t u => by cases fd <;> simp only [h1, ite_true, ite_false, Bool.false_eq_true, Prod.smul_fst, Prod.smul_snd, smul_eq_mul] <;> ring⟩
  map_vadd' θ v := by
    simp only [vadd_eq_add, IsLinearMap.mk'_apply]
    cases fd <;> simp only [h1, ite_true, ite_false, Bool.false_eq_true, Prod.fst_add, Prod.snd_add, Prod.fst_sub, Prod.snd_sub] <;> ring

lemma plane_is (fd : Bool) (y : ℝ) (p θ : ℝ × ℝ) : plane fd y p θ = hh fd y p + h1 fd y p (θ - p) := rfl

/-- `h` is below it. -/
lemma plane_above (fd : Bool) (y : ℝ) {p θ : ℝ × ℝ} (hp : 0 < p.1) (hθ : 0 < θ.1) : hh fd y θ ≤ plane fd y p θ := by
  have b {s : ℝ} (hs : s ∈ uIcc (0 : ℝ) 1) : 0 < (p + s • (θ - p)).1 := by
    rw [uIcc_of_le zero_le_one] at hs
    have e : (p + s • (θ - p)).1 = (1 - s) * p.1 + s * θ.1 := by simp only [Prod.fst_add, Prod.smul_fst, Prod.fst_sub, smul_eq_mul]; ring
    rw [e]
    rcases hs.1.eq_or_lt with h | h
    · rw [← h]; simpa using hp
    · exact add_pos_of_nonneg_of_pos (mul_nonneg (by linarith [hs.2]) hp.le) (mul_pos h hθ)
  have := above_tangent (F := fun s : ℝ => -hh fd y (p + s • (θ - p))) (F' := fun s => -h1 fd y (p + s • (θ - p)) (θ - p)) (F'' := fun s => -h2 fd y (p + s • (θ - p)) (θ - p)) (δ := 1) (β := 0)
    (fun s hs => (line_slopes fd y p (θ - p) (b hs)).1.neg) (fun s hs => (line_slopes fd y p (θ - p) (b hs)).2.neg) fun s hs => by
      have e := exp_pos ((p + s • (θ - p)).1 * y - (p + s • (θ - p)).2)
      cases fd <;> simp only [h2, ite_true, ite_false, Bool.false_eq_true]
      · have := mul_nonneg (sq_nonneg ((θ - p).1 * y - (θ - p).2)) e.le; linarith
      · have := mul_nonneg (sq_nonneg ((θ - p).1 * y - (θ - p).2)) e.le
        have := div_nonneg (sq_nonneg (θ - p).1) (sq_nonneg (p + s • (θ - p)).1); linarith
  simp only [zero_smul, add_zero, one_smul, add_sub_cancel, mul_one, zero_mul, zero_div] at this
  rw [plane_is]; linarith

/-- The inner maximum of a part: the largest, over the corners of its box, of `∑ (c / μ) e^T`. -/
noncomputable def top (fd : ι → Bool) (y c μ : ι → ℝ) (B : Box) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty fun s : Bool × Bool => ∑ i, c i / μ i * exp (plane (fd i) (y i) (middle B) (B.corner s))

/-- Bound (b) of Theorem 5 on the box. -/
noncomputable def bound (fd : ι → Bool) (y c : ι → ℝ) (C : Cell) : ℝ :=
  let μ := fun i => val (fd i) (y i) C.mid
  ∑ i, c i * log (μ i) - ∑ i, c i + max (C.w₀ * top fd y c μ C.P + (1 - C.w₀) * top fd y c μ C.Q) (C.w₁ * top fd y c μ C.P + (1 - C.w₁) * top fd y c μ C.Q)

lemma two_weights {w : ℝ} (h0 : 0 ≤ w) (h1 : w ≤ 1) : Weights fun k : Bool => if k then w else 1 - w := by
  refine ⟨fun k => by cases k <;> simp <;> linarith, by simp⟩

lemma lik2_mix (x : Place) : lik2 fd y c x = mixH c (fun k : Bool => if k then x.1 else 1 - x.1) fun i k => hh (fd i) (y i) (if k then x.2.1 else x.2.2) := by
  simp [lik2, mixH]

/-- Theorem 5 (b) for the box: `ℓ` is at most the bound everywhere on it. -/
theorem below_bound (hc : ∀ i, 0 ≤ c i) {C : Cell} (h : C.Ok) {x : Place} (hx : x ∈ C.pts) : lik2 fd y c x ≤ bound fd y c C := by
  have hm := pts_room h (mid_in h)
  have hr := pts_room h hx
  set μ := fun i => val (fd i) (y i) C.mid with hμ
  rw [lik2_mix]
  have := box_height_polygon (n := c) (μ := μ) (h := fun i (_ : Bool) θ => hh (fd i) (y i) θ) (T := fun i k => plane (fd i) (y i) (middle (if k then C.P else C.Q))) (B := fun k => if k then C.P else C.Q)
    (M := fun k => top fd y c μ (if k then C.P else C.Q)) (V := {fun k => if k then C.w₀ else 1 - C.w₀, fun k => if k then C.w₁ else 1 - C.w₁})
    (U := max (C.w₀ * top fd y c μ C.P + (1 - C.w₀) * top fd y c μ C.Q) (C.w₁ * top fd y c μ C.P + (1 - C.w₁) * top fd y c μ C.Q))
    (w := fun k => if k then x.1 else 1 - x.1) (θ := fun k => if k then x.2.1 else x.2.2) hc (fun i => val_pos _ _ hm.1 hm.2.1)
    (fun i k θ hθ => plane_above _ _ (by cases k <;> simp only [ite_true, ite_false, Bool.false_eq_true]; exacts [hm.2.2.2, hm.2.2.1]) hθ)
    (fun k => by cases k <;> simp only [ite_true, ite_false, Bool.false_eq_true]; exacts [h.2.2.2.2.1, h.2.2.2.1.1])
    (fun k s => Finset.le_sup' (fun s : Bool × Bool => ∑ i, c i / μ i * exp (plane (fd i) (y i) (middle (if k then C.P else C.Q)) ((if k then C.P else C.Q).corner s))) (Finset.mem_univ s))
    (fun v hv => by
      rcases hv with rfl | rfl
      · simp only [Fintype.sum_bool, ite_true, ite_false, Bool.false_eq_true]; exact le_max_left _ _
      · simp only [Fintype.sum_bool, ite_true, ite_false, Bool.false_eq_true]; exact le_max_right _ _)
    (two_weights hr.1 hr.2.1) ?_ (fun k => by cases k <;> simp only [ite_true, ite_false, Bool.false_eq_true]; exacts [hx.2.2.2, hx.2.2.1])
  · exact this
  · rw [convexHull_pair, segment_eq_image]
    rcases h.2.1.eq_or_lt with e | e
    · refine ⟨0, ⟨le_rfl, zero_le_one⟩, ?_⟩
      have : x.1 = C.w₀ := le_antisymm (e ▸ hx.2.1) hx.1
      funext k; cases k <;> simp [this]
    · have d : 0 < C.w₁ - C.w₀ := sub_pos.mpr e
      refine ⟨(x.1 - C.w₀) / (C.w₁ - C.w₀), ⟨div_nonneg (by linarith [hx.1]) d.le, (div_le_one d).mpr (by linarith [hx.2.1])⟩, ?_⟩
      funext k
      cases k <;> simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, ite_true, ite_false, Bool.false_eq_true] <;> field_simp <;> ring

/-- "Bound (b) is taken at one corner of each part's box and one corner of the range of weights. Together they are a point of the box." -/
lemma bound_at {C : Cell} (h : C.Ok) : ∃ z ∈ C.pts, bound fd y c C = ∑ i, c i * log (val (fd i) (y i) C.mid) - ∑ i, c i +
    (z.1 * ∑ i, c i / val (fd i) (y i) C.mid * exp (plane (fd i) (y i) (middle C.P) z.2.1) + (1 - z.1) * ∑ i, c i / val (fd i) (y i) C.mid * exp (plane (fd i) (y i) (middle C.Q) z.2.2)) := by
  set μ := fun i => val (fd i) (y i) C.mid with hμ
  obtain ⟨s, -, hs⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty fun s : Bool × Bool => ∑ i, c i / μ i * exp (plane (fd i) (y i) (middle C.P) (C.P.corner s))
  obtain ⟨t, -, ht⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty fun s : Bool × Bool => ∑ i, c i / μ i * exp (plane (fd i) (y i) (middle C.Q) (C.Q.corner s))
  have P := corner_in h.2.2.2.1 s
  have Q := corner_in h.2.2.2.2 t
  have b : bound fd y c C = ∑ i, c i * log (μ i) - ∑ i, c i + max (C.w₀ * top fd y c μ C.P + (1 - C.w₀) * top fd y c μ C.Q) (C.w₁ * top fd y c μ C.P + (1 - C.w₁) * top fd y c μ C.Q) := rfl
  have e1 : top fd y c μ C.P = _ := hs
  have e2 : top fd y c μ C.Q = _ := ht
  rcases max_choice (C.w₀ * top fd y c μ C.P + (1 - C.w₀) * top fd y c μ C.Q) (C.w₁ * top fd y c μ C.P + (1 - C.w₁) * top fd y c μ C.Q) with e | e
  · exact ⟨(C.w₀, C.P.corner s, C.Q.corner t), ⟨le_rfl, h.2.1, P, Q⟩, by rw [b, e, e1, e2]⟩
  · exact ⟨(C.w₁, C.P.corner s, C.Q.corner t), ⟨h.2.1, le_rfl, P, Q⟩, by rw [b, e, e1, e2]⟩

/-- A place with `ℓ < m` has a neighbourhood in which every box has a bound of at most `m`. -/
theorem bound_near (hc : ∀ i, 0 ≤ c i) {x : Place} (hx : x ∈ Room) {m : ℝ} (hm : lik2 fd y c x < m) : ∃ ρ > 0, ∀ C : Cell, C.Ok → C.pts ⊆ Metric.ball x ρ → bound fd y c C ≤ m := by
  obtain ⟨w0, w1, b1, b2⟩ := hx
  -- a bounded set round `x`
  set β := min x.2.1.1 x.2.2.1 / 2 with hβ
  have β0 : 0 < β := half_pos (lt_min b1 b2)
  have β1 : β < x.2.1.1 := (half_lt_self (lt_min b1 b2)).trans_le (min_le_left _ _)
  have β2 : β < x.2.2.1 := (half_lt_self (lt_min b1 b2)).trans_le (min_le_right _ _)
  set β₁ := x.2.1.1 + x.2.2.1 + 1 with hβ₁
  set Z := ∑ i, (|x.2.1.1 * y i - x.2.1.2| + |x.2.2.1 * y i - x.2.2.2| + 1) with hZ
  have Zi (i : ι) : |x.2.1.1 * y i - x.2.1.2| < Z ∧ |x.2.2.1 * y i - x.2.2.2| < Z := by
    have : |x.2.1.1 * y i - x.2.1.2| + |x.2.2.1 * y i - x.2.2.2| + 1 ≤ Z :=
      Finset.single_le_sum (f := fun i => |x.2.1.1 * y i - x.2.1.2| + |x.2.2.1 * y i - x.2.2.2| + 1) (fun i _ => by positivity) (Finset.mem_univ i)
    have a := abs_nonneg (x.2.1.1 * y i - x.2.1.2)
    have b := abs_nonneg (x.2.2.1 * y i - x.2.2.2)
    constructor <;> linarith
  obtain ⟨K, K0, hK⟩ := loss_on_box (κ := Bool) (n := c) hc fd y (β := β) (β₁ := β₁) (Z := Z) β0
  set l := lik2 fd y c x with hl
  have o : ∀ᶠ z : Place in 𝓝 x, (β < z.2.1.1 ∧ β < z.2.2.1) ∧ (z.2.1.1 < β₁ ∧ z.2.2.1 < β₁) ∧ (∀ i, |z.2.1.1 * y i - z.2.1.2| < Z ∧ |z.2.2.1 * y i - z.2.2.2| < Z) ∧ lik2 fd y c z < (l + m) / 2 := by
    have c1 : Continuous fun z : Place => z.2.1.1 := by fun_prop
    have c2 : Continuous fun z : Place => z.2.2.1 := by fun_prop
    have c3 (i : ι) : Continuous fun z : Place => |z.2.1.1 * y i - z.2.1.2| := by fun_prop
    have c4 (i : ι) : Continuous fun z : Place => |z.2.2.1 * y i - z.2.2.2| := by fun_prop
    refine (((c1.tendsto x).eventually (lt_mem_nhds β1)).and ((c2.tendsto x).eventually (lt_mem_nhds β2))).and ((((c1.tendsto x).eventually (gt_mem_nhds (by linarith))).and
      ((c2.tendsto x).eventually (gt_mem_nhds (by linarith)))).and ((eventually_all.mpr fun i => (((c3 i).tendsto x).eventually (gt_mem_nhds (Zi i).1)).and (((c4 i).tendsto x).eventually (gt_mem_nhds (Zi i).2))).and ?_))
    exact (lik_cont ⟨w0, w1, b1, b2⟩).tendsto.eventually (gt_mem_nhds (by linarith))
  obtain ⟨r, r0, hr⟩ := Metric.eventually_nhds_iff.mp o
  -- the size: `K (2 ρ) ≤ 1` and `K (2 ρ)² ≤ (m - l) / 2`
  set ρ := min r (min (1 / (2 * K)) ((m - l) / 4)) with hρ
  have ρ0 : 0 < ρ := lt_min r0 (lt_min (by positivity) (by linarith))
  have ρ1 : K * (2 * ρ) ≤ 1 := by
    have : ρ ≤ 1 / (2 * K) := (min_le_right _ _).trans (min_le_left _ _)
    rw [le_div_iff₀ (by positivity)] at this; linarith
  have ρ2 : 2 * ρ ≤ (m - l) / 2 := by
    have : ρ ≤ (m - l) / 4 := (min_le_right _ _).trans (min_le_right _ _)
    linarith
  refine ⟨ρ, ρ0, fun C hC hsub => ?_⟩
  have near {z : Place} (hz : z ∈ C.pts) := hr ((Metric.mem_ball.mp (hsub hz)).trans_le (min_le_left _ _))
  have two {u v : Place} (hu : u ∈ C.pts) (hv : v ∈ C.pts) : dist u v ≤ 2 * ρ := by
    have a := Metric.mem_ball.mp (hsub hu)
    have b := Metric.mem_ball.mp (hsub hv)
    rw [dist_comm] at b
    linarith [dist_triangle u x v]
  have parts {u v : Place} (hu : u ∈ C.pts) (hv : v ∈ C.pts) : |u.1 - v.1| ≤ 2 * ρ ∧ (|u.2.1.1 - v.2.1.1| ≤ 2 * ρ ∧ |u.2.1.2 - v.2.1.2| ≤ 2 * ρ) ∧ |u.2.2.1 - v.2.2.1| ≤ 2 * ρ ∧ |u.2.2.2 - v.2.2.2| ≤ 2 * ρ := by
    have := two hu hv
    simp only [Prod.dist_eq, max_le_iff, Real.dist_eq] at this
    exact this
  obtain ⟨z, hz, ez⟩ := bound_at (fd := fd) (y := y) (c := c) hC
  have hmid := mid_in hC
  have rz := pts_room hC hz
  have rm := pts_room hC hmid
  have key := hK (2 * ρ) (by positivity) ρ1 (fun k => if k then z.1 else 1 - z.1) (fun k => if k then C.mid.1 else 1 - C.mid.1) (fun k => if k then z.2.1 else z.2.2) (fun k => if k then C.mid.2.1 else C.mid.2.2)
    (fun _ k => if k then C.mid.2.1 else C.mid.2.2) (two_weights rz.1 rz.2.1) (two_weights rm.1 rm.2.1)
    (fun k => by
      have := (parts hz hmid).1
      cases k <;> simp only [ite_true, ite_false, Bool.false_eq_true]
      · rw [show 1 - z.1 - (1 - C.mid.1) = -(z.1 - C.mid.1) by ring, abs_neg]; exact this
      · exact this)
    (fun k => by cases k <;> simp only [ite_true, ite_false, Bool.false_eq_true]; exacts [⟨(near hz).1.2.le, (near hmid).1.2.le, (near hmid).2.1.2.le⟩, ⟨(near hz).1.1.le, (near hmid).1.1.le, (near hmid).2.1.1.le⟩])
    (fun _ k => by cases k <;> simp only [ite_true, ite_false, Bool.false_eq_true]; exacts [(near hmid).1.2.le, (near hmid).1.1.le])
    (fun i k => by
      cases k <;> simp only [ite_true, ite_false, Bool.false_eq_true]
      exacts [⟨((near hz).2.2.1 i).2.le, ((near hmid).2.2.1 i).2.le, ((near hmid).2.2.1 i).2.le⟩, ⟨((near hz).2.2.1 i).1.le, ((near hmid).2.2.1 i).1.le, ((near hmid).2.2.1 i).1.le⟩])
    (fun k => by cases k <;> simp only [ite_true, ite_false, Bool.false_eq_true]; exacts [(parts hz hmid).2.2, (parts hz hmid).2.1])
    (fun _ k => by cases k <;> simp only [ite_true, ite_false, Bool.false_eq_true]; exacts [(parts hz hmid).2.2, (parts hz hmid).2.1])
  rw [← lik2_mix] at key
  simp only [Fintype.sum_bool, ite_true, ite_false, Bool.false_eq_true] at key
  have low := (near hz).2.2.2
  have sq : K * (2 * ρ) ^ 2 ≤ (m - l) / 2 := by
    have := mul_le_mul_of_nonneg_right ρ1 (by positivity : 0 ≤ 2 * ρ)
    linarith
  have : bound fd y c C ≤ lik2 fd y c z + K * (2 * ρ) ^ 2 := by rw [ez]; exact key
  linarith

/-- Two places of a small box are near each other: with `b ≤ M` and `|a| ≤ M` at one of them, within `(2 M + 1) δ`. -/
lemma small_near {C : Cell} (h : C.Ok) {δ M : ℝ} (hδ : C.Small δ) (hδ1 : δ ≤ 1) (hM : 0 ≤ M) {p q : Place} (hp : p ∈ C.pts) (hq : q ∈ C.pts) (m1 : p.2.1.1 ≤ M ∧ |p.2.1.2 / p.2.1.1| ≤ M) (m2 : p.2.2.1 ≤ M ∧ |p.2.2.2 / p.2.2.1| ≤ M) :
    dist q p ≤ (2 * M + 1) * δ := by
  have δ0 : 0 ≤ δ := by linarith [h.2.1, hδ.1]
  have Mδ := mul_nonneg hM δ0
  have δ2 : δ * δ ≤ δ := mul_le_of_le_one_right δ0 hδ1
  have part {B : Box} (hB : Legal B) (s1 : B.b₁ - B.b₀ ≤ δ) (s2 : B.a₁ - B.a₀ ≤ δ) {u v : ℝ × ℝ} (hu : B.Has u) (hv : B.Has v) (m : u.1 ≤ M ∧ |u.2 / u.1| ≤ M) : dist v u ≤ (2 * M + 1) * δ := by
    obtain ⟨u1, u2, u3, u4⟩ := hu
    obtain ⟨v1, v2, v3, v4⟩ := hv
    have u0 := hB.1.trans_le u1
    have v0 := hB.1.trans_le v1
    set a := u.2 / u.1 with ha
    set a' := v.2 / v.1 with ha'
    have e1 : u.2 = a * u.1 := (div_mul_cancel₀ _ u0.ne').symm
    have e2 : v.2 = a' * v.1 := (div_mul_cancel₀ _ v0.ne').symm
    have a1 : B.a₀ ≤ a := (le_div_iff₀ u0).mpr u3
    have a2 : a ≤ B.a₁ := (div_le_iff₀ u0).mpr u4
    have a3 : B.a₀ ≤ a' := (le_div_iff₀ v0).mpr v3
    have a4 : a' ≤ B.a₁ := (div_le_iff₀ v0).mpr v4
    have da : |a' - a| ≤ δ := abs_le.mpr ⟨by linarith, by linarith⟩
    have db : |v.1 - u.1| ≤ δ := abs_le.mpr ⟨by linarith, by linarith⟩
    rw [Prod.dist_eq, max_le_iff, Real.dist_eq, Real.dist_eq]
    refine ⟨by linarith, ?_⟩
    have e : v.2 - u.2 = (a' - a) * v.1 + a * (v.1 - u.1) := by rw [e1, e2]; ring
    rw [e]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul, abs_of_pos v0]
    have t1 : |a' - a| * v.1 ≤ δ * (M + δ) := mul_le_mul da (by linarith [(abs_le.mp db).2, m.1]) v0.le δ0
    have t2 : |a| * |v.1 - u.1| ≤ M * δ := mul_le_mul m.2 db (abs_nonneg _) hM
    linarith
  obtain ⟨s0, ⟨s1, s2⟩, s3, s4⟩ := hδ
  rw [Prod.dist_eq, max_le_iff, Prod.dist_eq (x := q.2), max_le_iff]
  refine ⟨?_, part h.2.2.2.1 s1 s2 hp.2.2.1 hq.2.2.1 m1, part h.2.2.2.2 s3 s4 hp.2.2.2 hq.2.2.2 m2⟩
  rw [Real.dist_eq]
  have : |q.1 - p.1| ≤ δ := abs_le.mpr ⟨by linarith [hp.2.1, hq.1], by linarith [hp.1, hq.2.1]⟩
  linarith

end Surpyval.MixtureHighestPeakCells

#print axioms Surpyval.MixtureHighestPeakCells.below_bound
#print axioms Surpyval.MixtureHighestPeakCells.bound_near
#print axioms Surpyval.MixtureHighestPeakCells.small_near
