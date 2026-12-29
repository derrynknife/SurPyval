import SurpyvalProofs.SemiparametricArrives
import SurpyvalProofs.GeneralLogConcave

/-!
# Proportional hazards with a free baseline: intervals, one cause, no truncation

**Theorem 1**, Lemma C and the corollary of `docs/proofs/semiparametric.rst`, over the baselines with one value for each block of ends. That no other curve does better is shown in `SemiparametricBlocks.lean`.

`θ k` is the log of the cumulative baseline hazard in block `k`. A row has a left end in one block, a right end in one, or both (`Known`).

* `intervals_best_iff`: there is a best answer exactly if no direction separates strictly;
* `intervals_same_chance`, `intervals_one_best`: all best answers give every row the same chance, and there is one only if no direction but 0 is level;
* `intervals_no_lower_peak`: a point from which the log-likelihood rises in no direction is a best answer;
* `intervals_climb`: the climb of Lemma B arrives;
* `separates_iff`: **Lemma C**; `intervals_drops_out`: the corollary.
-/

open Real Finset
open scoped Matrix

namespace Surpyval.SemiparametricIntervals

open SemiparametricLemmas GeneralLogConcave

variable {p m : ℕ} {ι : Type*} [Fintype ι]

/-! ## The data and the likelihood -/

/-- What is known of a unit: it failed after its left end, in block `a`, and by its right end, in block `b`; it was still running at `a`; or it was found failed at `b`. -/
inductive Known (m : ℕ) where
  | between (a b : Fin m) (h : a < b)
  | running (a : Fin m)
  | found (b : Fin m)

/-- `n` units with the covariates `z`. -/
structure IntRow (p m : ℕ) where
  known : Known m
  z : Fin p → ℝ
  n : ℝ

/-- The parameters: the coefficients, and the log of the cumulative baseline hazard in each block. -/
abbrev Par (p m : ℕ) := (Fin p → ℝ) × (Fin m → ℝ)

/-- The chance to live past a block with the cumulative baseline hazard `exp t`, and the log of the hazard ratio `e`. -/
noncomputable def lives (t e : ℝ) : ℝ := exp (-(exp t * exp e))

/-- The chance of what is known. -/
noncomputable def IntRow.chance (r : IntRow p m) (x : Par p m) : ℝ :=
  match r.known with
  | .between a b _ => lives (x.2 a) (x.1 ⬝ᵥ r.z) - lives (x.2 b) (x.1 ⬝ᵥ r.z)
  | .running a => lives (x.2 a) (x.1 ⬝ᵥ r.z)
  | .found b => 1 - lives (x.2 b) (x.1 ⬝ᵥ r.z)

/-- The log-likelihood. -/
noncomputable def intLik (D : ι → IntRow p m) (x : Par p m) : ℝ := ∑ i, (D i).n * log ((D i).chance x)

/-- The block of the left end, and of the right end, if there is one. -/
def Known.left : Known m → Option (Fin m)
  | between a _ _ => some a
  | running a => some a
  | found _ => none

def Known.right : Known m → Option (Fin m)
  | between _ b _ => some b
  | running _ => none
  | found b => some b

/-- The data: weights above 0, and in every block a left end and a right end. -/
structure Legal (D : ι → IntRow p m) : Prop where
  pos : ∀ i, 0 < (D i).n
  left : ∀ k, ∃ i, (D i).known.left = some k
  right : ∀ k, ∃ i, (D i).known.right = some k

/-- The parameters where the likelihood is above 0: the baseline does not fall, and no row has the chance 0. -/
def Fine (D : ι → IntRow p m) (x : Par p m) : Prop := Monotone x.2 ∧ ∀ i, 0 < (D i).chance x

/-- `x` is a best answer. -/
def BestInt (D : ι → IntRow p m) (x : Par p m) : Prop := Fine D x ∧ ∀ y, Fine D y → intLik D y ≤ intLik D x

/-! ## The parts, in the plane of the two ends -/

/-- The set where a part is finite, and the part. A row with one end has it twice, with half of the part for each. -/
def Known.fine : Known m → Set (ℝ × ℝ)
  | between _ _ _ => {q | q.1 < q.2}
  | running _ => Set.univ
  | found _ => Set.univ

noncomputable def Known.part (k : Known m) (n : ℝ) (q : ℝ × ℝ) : ℝ :=
  match k with
  | between _ _ _ => n * log (exp (-exp q.1) - exp (-exp q.2))
  | running _ => n * (-(exp q.1 + exp q.2) / 2)
  | found _ => n * ((log (1 - exp (-exp q.1)) + log (1 - exp (-exp q.2))) / 2)

/-- The two ends of a row, on the scale of `W`. -/
noncomputable def ends (r : IntRow p m) : Par p m →ₗ[ℝ] ℝ × ℝ where
  toFun x := match r.known with
    | .between a b _ => (x.2 a + x.1 ⬝ᵥ r.z, x.2 b + x.1 ⬝ᵥ r.z)
    | .running a => (x.2 a + x.1 ⬝ᵥ r.z, x.2 a + x.1 ⬝ᵥ r.z)
    | .found b => (x.2 b + x.1 ⬝ᵥ r.z, x.2 b + x.1 ⬝ᵥ r.z)
  map_add' x y := by cases r.known <;> simp [add_dotProduct] <;> first | (constructor <;> ring) | ring
  map_smul' c x := by cases r.known <;> simp [smul_dotProduct] <;> first | (constructor <;> ring) | ring

/-- All the ends. -/
noncomputable def all (D : ι → IntRow p m) : Par p m →ₗ[ℝ] (ι → ℝ × ℝ) := LinearMap.pi fun i => ends (D i)

noncomputable def total (D : ι → IntRow p m) (u : ι → ℝ × ℝ) : ℝ := ∑ i, (D i).known.part (D i).n (u i)

def FineU (D : ι → IntRow p m) : Set (ι → ℝ × ℝ) := ⋂ i, (LinearMap.proj i : (ι → ℝ × ℝ) →ₗ[ℝ] ℝ × ℝ) ⁻¹' (D i).known.fine

lemma lives_eq (t e : ℝ) : lives t e = exp (-exp (t + e)) := by rw [lives, exp_add]

lemma found_pos (t : ℝ) : 0 < 1 - exp (-exp t) ∧ 1 - exp (-exp t) < 1 :=
  ⟨sub_pos.2 (by rw [← exp_zero]; exact exp_lt_exp.2 (neg_lt_zero.2 (exp_pos t))), by linarith [exp_pos (-exp t)]⟩

lemma chance_pos_iff (r : IntRow p m) (x : Par p m) : 0 < r.chance x ↔ ends r x ∈ r.known.fine := by
  obtain ⟨k, z, n⟩ := r
  cases k with
  | between a b h => simp only [IntRow.chance, ends, Known.fine, LinearMap.coe_mk, AddHom.coe_mk, Set.mem_ofPred_eq, lives_eq, sub_pos, exp_lt_exp, neg_lt_neg_iff]
  | running a => simp [IntRow.chance, Known.fine, lives, exp_pos]
  | found b => simp only [IntRow.chance, Known.fine, Set.mem_univ, iff_true, lives_eq]; exact (found_pos _).1

lemma part_eq (r : IntRow p m) (x : Par p m) : r.known.part r.n (ends r x) = r.n * log (r.chance x) := by
  obtain ⟨k, z, n⟩ := r
  cases k with
  | between a b h => simp only [IntRow.chance, ends, Known.part, LinearMap.coe_mk, AddHom.coe_mk, lives_eq]
  | running a => simp only [IntRow.chance, ends, Known.part, LinearMap.coe_mk, AddHom.coe_mk, lives_eq, log_exp]; ring
  | found b => simp only [IntRow.chance, ends, Known.part, LinearMap.coe_mk, AddHom.coe_mk, lives_eq]; ring

lemma total_eq (D : ι → IntRow p m) (x : Par p m) : total D (all D x) = intLik D x := sum_congr rfl fun i _ => part_eq (D i) x

omit [Fintype ι] in
lemma fine_iff (D : ι → IntRow p m) (x : Par p m) : all D x ∈ FineU D ↔ ∀ i, 0 < (D i).chance x := by
  simp only [FineU, Set.mem_iInter, chance_pos_iff]; rfl

lemma running_strict : StrictConcaveOn ℝ Set.univ fun z : ℝ => -exp z := strictConvexOn_exp.neg

lemma found_strict : StrictConcaveOn ℝ Set.univ fun z : ℝ => log (1 - exp (-exp z)) := sev_law.log_below_strictConcave sev_slope_falls

/-- Half of a strictly concave function at each of two places. -/
lemma halves {f : ℝ → ℝ} (hf : StrictConcaveOn ℝ Set.univ f) : StrictConcaveOn ℝ Set.univ fun q : ℝ × ℝ => (f q.1 + f q.2) / 2 := by
  refine ⟨convex_univ, fun x _ y _ hxy a b ha hb hab => ?_⟩
  have h1 := hf.concaveOn.2 (Set.mem_univ x.1) (Set.mem_univ y.1) ha.le hb.le hab
  have h2 := hf.concaveOn.2 (Set.mem_univ x.2) (Set.mem_univ y.2) ha.le hb.le hab
  simp only [smul_eq_mul, Prod.fst_add, Prod.smul_fst, Prod.snd_add, Prod.smul_snd] at h1 h2 ⊢
  by_cases h : x.1 = y.1
  · have h' : x.2 ≠ y.2 := fun h' => hxy (Prod.ext h h')
    have := hf.2 (Set.mem_univ x.2) (Set.mem_univ y.2) h' ha hb hab
    simp only [smul_eq_mul] at this; linarith
  · have := hf.2 (Set.mem_univ x.1) (Set.mem_univ y.1) h ha hb hab
    simp only [smul_eq_mul] at this; linarith

lemma scaled {s : Set (ℝ × ℝ)} {f : ℝ × ℝ → ℝ} (hf : StrictConcaveOn ℝ s f) {n : ℝ} (hn : 0 < n) : StrictConcaveOn ℝ s fun q => n * f q := by
  refine ⟨hf.1, fun x hx y hy hxy a b ha hb hab => ?_⟩
  have := mul_lt_mul_of_pos_left (hf.2 hx hy hxy ha hb hab) hn
  simp only [smul_eq_mul] at this ⊢; linarith

lemma part_strict (k : Known m) {n : ℝ} (hn : 0 < n) : StrictConcaveOn ℝ k.fine (k.part n) := by
  cases k with
  | between a b h =>
    refine scaled ?_ hn
    have := sev_law.log_range_strictConcave sev_slope_falls
    refine this.congr fun q _ => ?_
    simp only; congr 1; ring
  | running a => exact scaled ((halves running_strict).congr fun q _ => by simp only; ring) hn
  | found b => exact scaled (halves found_strict) hn

lemma part_nonpos (k : Known m) {n : ℝ} (hn : 0 < n) : ∀ q ∈ k.fine, k.part n q ≤ 0 := by
  cases k with
  | between a b h =>
    intro q hq
    have h1 : 0 < exp (-exp q.1) - exp (-exp q.2) := sub_pos.2 (exp_lt_exp.2 (neg_lt_neg (exp_lt_exp.2 hq)))
    have h2 : exp (-exp q.1) ≤ 1 := exp_le_one_iff.2 (neg_nonpos.2 (exp_pos _).le)
    exact mul_nonpos_of_nonneg_of_nonpos hn.le (log_nonpos h1.le (by linarith [exp_pos (-exp q.2)]))
  | running a => intro q _; exact mul_nonpos_of_nonneg_of_nonpos hn.le (by have := exp_pos q.1; have := exp_pos q.2; linarith)
  | found b =>
    intro q _
    have h1 := found_pos q.1; have h2 := found_pos q.2
    exact mul_nonpos_of_nonneg_of_nonpos hn.le (by linarith [log_nonpos h1.1.le h1.2.le, log_nonpos h2.1.le h2.2.le])

lemma part_smooth (k : Known m) (n : ℝ) : ContDiffOn ℝ 2 (k.part n) k.fine := by
  have e : ContDiff ℝ 2 fun z : ℝ => exp (-exp z) := contDiff_exp.comp contDiff_exp.neg
  cases k with
  | between a b h => exact contDiffOn_const.mul (((e.comp contDiff_fst).sub (e.comp contDiff_snd)).contDiffOn.log fun q hq => (sub_pos.2 (exp_lt_exp.2 (neg_lt_neg (exp_lt_exp.2 hq)))).ne')
  | running a => exact (contDiff_const.mul (((contDiff_exp.comp contDiff_fst).add (contDiff_exp.comp contDiff_snd)).neg.div_const 2)).contDiffOn
  | found b =>
    have h : ContDiff ℝ 2 fun z : ℝ => log (1 - exp (-exp z)) := (contDiff_const.sub e).log fun z => (found_pos z).1.ne'
    exact (contDiff_const.mul (((h.comp contDiff_fst).add (h.comp contDiff_snd)).div_const 2)).contDiffOn

lemma fine_open (k : Known m) : IsOpen k.fine := by
  cases k with
  | between a b h => exact isOpen_lt continuous_fst continuous_snd
  | running a => exact isOpen_univ
  | found b => exact isOpen_univ

lemma part_closed (k : Known m) {n : ℝ} (hn : 0 < n) : ClosedFn k.fine (k.part n) := fun t => by
  have closed : ∀ {k : Known m}, k.fine = Set.univ → IsClosed {u | u ∈ k.fine ∧ t ≤ k.part n u} := fun {k} h => by
    have e : {u | u ∈ k.fine ∧ t ≤ k.part n u} = k.part n ⁻¹' Set.Ici t := by ext; simp [h]
    have c : Continuous (k.part n) := continuousOn_univ.1 (h ▸ (part_smooth k n).continuousOn)
    rw [e]; exact isClosed_Ici.preimage c
  cases k with
  | between a b h =>
    have e : {u | u ∈ (Known.between a b h).fine ∧ t ≤ (Known.between a b h).part n u} = {u : ℝ × ℝ | exp (t / n) ≤ exp (-exp u.1) - exp (-exp u.2)} := by
      ext u
      have key : 0 < exp (-exp u.1) - exp (-exp u.2) → (t ≤ n * log (exp (-exp u.1) - exp (-exp u.2)) ↔ exp (t / n) ≤ exp (-exp u.1) - exp (-exp u.2)) := fun h => by
        rw [← div_le_iff₀' hn, le_log_iff_exp_le h]
      constructor
      · rintro ⟨h1, h2⟩; exact (key (sub_pos.2 (exp_lt_exp.2 (neg_lt_neg (exp_lt_exp.2 h1))))).1 h2
      · intro h
        have h1 : 0 < exp (-exp u.1) - exp (-exp u.2) := (exp_pos _).trans_le h
        exact ⟨exp_lt_exp.1 (neg_lt_neg_iff.1 (exp_lt_exp.1 (sub_pos.1 h1))), (key h1).2 h⟩
    rw [e]; exact isClosed_le continuous_const (by fun_prop)
  | running a => exact closed rfl
  | found b => exact closed rfl

lemma total_strict {D : ι → IntRow p m} (hD : ∀ i, 0 < (D i).n) : StrictConcaveOn ℝ (FineU D) (total D) :=
  strict_sum (fun i => (LinearMap.proj i : (ι → ℝ × ℝ) →ₗ[ℝ] ℝ × ℝ)) (fun i => part_strict _ (hD i)) fun _ _ h => funext h

lemma total_closed {D : ι → IntRow p m} (hD : ∀ i, 0 < (D i).n) : ClosedFn (FineU D) (total D) := by
  refine closed_sum (F := fun i (u : ι → ℝ × ℝ) => (D i).known.part (D i).n (u i)) (fun i t => ?_) (fun i => ?_) fun i u hu => part_nonpos _ (hD i) _ hu
  · have h : IsClosed ((fun u : ι → ℝ × ℝ => u i) ⁻¹' {v | v ∈ (D i).known.fine ∧ t ≤ (D i).known.part (D i).n v}) := (part_closed (D i).known (hD i) t : IsClosed _).preimage (continuous_apply i)
    exact h
  · exact (part_smooth (D i).known (D i).n).continuousOn.comp (continuous_apply i).continuousOn fun u hu => hu

lemma total_smooth (D : ι → IntRow p m) : ContDiffOn ℝ 2 (total D) (FineU D) :=
  ContDiffOn.sum fun i _ => (part_smooth (D i).known (D i).n).comp (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : ι => ℝ × ℝ) i).contDiff.contDiffOn fun _ hu => Set.mem_iInter.1 hu i

lemma fineU_open (D : ι → IntRow p m) : IsOpen (FineU D) := isOpen_iInter_of_finite fun i => (fine_open (D i).known).preimage (continuous_apply i)

/-- The order of the blocks. -/
def order : {q : Fin m × Fin m // q.1 ≤ q.2} → Par p m →ₗ[ℝ] ℝ := fun q =>
  { toFun := fun x => x.2 q.1.2 - x.2 q.1.1
    map_add' := fun x y => by simp; ring
    map_smul' := fun c x => by simp; ring }

lemma order_iff (x : Par p m) : x ∈ Poly (order (p := p) (m := m)) 0 ↔ Monotone x.2 :=
  ⟨fun h a b hab => sub_nonneg.1 (h ⟨(a, b), hab⟩), fun h q => sub_nonneg.2 (h q.2)⟩

lemma best_iff (D : ι → IntRow p m) (x : Par p m) : BestInt D x ↔ Best (Poly order 0) (all D) (FineU D) (total D) x := by
  simp only [BestInt, Best, Fine, order_iff, fine_iff, total_eq]
  exact ⟨fun h => ⟨h.1.1, h.1.2, fun y h1 h2 => h.2 y ⟨h1, h2⟩⟩, fun h => ⟨⟨h.1, h.2.1⟩, fun y hy => h.2.2 y hy.1 hy.2⟩⟩

/-! ## Directions -/

/-- `d` separates, with the numbers `g`: these do not fall from block to block, and with `v = d ⬝ z` a row has `g + v ≤ 0` at its left end and `g + v ≥ 0` at its right end. -/
def Separates (D : ι → IntRow p m) (d : Fin p → ℝ) (g : Fin m → ℝ) : Prop :=
  Monotone g ∧ ∀ i, (∀ a, (D i).known.left = some a → g a + d ⬝ᵥ (D i).z ≤ 0) ∧ ∀ b, (D i).known.right = some b → 0 ≤ g b + d ⬝ᵥ (D i).z

/-- It does so strictly: one of the inequalities is strict. -/
def Strictly (D : ι → IntRow p m) (d : Fin p → ℝ) (g : Fin m → ℝ) : Prop :=
  Separates D d g ∧ ∃ i, (∃ a, (D i).known.left = some a ∧ g a + d ⬝ᵥ (D i).z < 0) ∨ ∃ b, (D i).known.right = some b ∧ 0 < g b + d ⬝ᵥ (D i).z

/-- `d` is level: some numbers `g`, in any order, make all of these 0. -/
def Level (D : ι → IntRow p m) (d : Fin p → ℝ) : Prop :=
  ∃ g : Fin m → ℝ, ∀ i, (∀ a, (D i).known.left = some a → g a + d ⬝ᵥ (D i).z = 0) ∧ ∀ b, (D i).known.right = some b → g b + d ⬝ᵥ (D i).z = 0

lemma lives_anti {t e t' e' : ℝ} : lives t e ≤ lives t' e' ↔ t' + e' ≤ t + e := by rw [lives_eq, lives_eq, exp_le_exp, neg_le_neg_iff, exp_le_exp]
lemma lives_strict {t e t' e' : ℝ} : lives t e < lives t' e' ↔ t' + e' < t + e := by rw [lives_eq, lives_eq, exp_lt_exp, neg_lt_neg_iff, exp_lt_exp]

/-- Along a separating direction no row's chance falls, and that of a row with a strict inequality rises. -/
lemma chance_grows (r : IntRow p m) (x w : Par p m) (hl : ∀ a, r.known.left = some a → w.2 a + w.1 ⬝ᵥ r.z ≤ 0) (hr : ∀ b, r.known.right = some b → 0 ≤ w.2 b + w.1 ⬝ᵥ r.z) :
    r.chance x ≤ r.chance (x + w) ∧
      ((∃ a, r.known.left = some a ∧ w.2 a + w.1 ⬝ᵥ r.z < 0) ∨ (∃ b, r.known.right = some b ∧ 0 < w.2 b + w.1 ⬝ᵥ r.z) → r.chance x < r.chance (x + w)) := by
  obtain ⟨k, z, n⟩ := r
  have L : ∀ a, w.2 a + w.1 ⬝ᵥ z ≤ 0 → lives (x.2 a) (x.1 ⬝ᵥ z) ≤ lives ((x + w).2 a) ((x + w).1 ⬝ᵥ z) := fun a h => by
    rw [lives_anti]; simp only [Prod.snd_add, Prod.fst_add, Pi.add_apply, add_dotProduct]; linarith
  have R : ∀ a, 0 ≤ w.2 a + w.1 ⬝ᵥ z → lives ((x + w).2 a) ((x + w).1 ⬝ᵥ z) ≤ lives (x.2 a) (x.1 ⬝ᵥ z) := fun a h => by
    rw [lives_anti]; simp only [Prod.snd_add, Prod.fst_add, Pi.add_apply, add_dotProduct]; linarith
  have L' : ∀ a, w.2 a + w.1 ⬝ᵥ z < 0 → lives (x.2 a) (x.1 ⬝ᵥ z) < lives ((x + w).2 a) ((x + w).1 ⬝ᵥ z) := fun a h => by
    rw [lives_strict]; simp only [Prod.snd_add, Prod.fst_add, Pi.add_apply, add_dotProduct]; linarith
  have R' : ∀ a, 0 < w.2 a + w.1 ⬝ᵥ z → lives ((x + w).2 a) ((x + w).1 ⬝ᵥ z) < lives (x.2 a) (x.1 ⬝ᵥ z) := fun a h => by
    rw [lives_strict]; simp only [Prod.snd_add, Prod.fst_add, Pi.add_apply, add_dotProduct]; linarith
  cases k with
  | between a b h =>
    have h1 := L a (hl a rfl); have h2 := R b (hr b rfl)
    refine ⟨sub_le_sub h1 h2, ?_⟩
    rintro (⟨a', e, h3⟩ | ⟨b', e, h3⟩)
    · obtain rfl : a = a' := Option.some.inj e
      have := L' a h3; simp only [IntRow.chance]; linarith
    · obtain rfl : b = b' := Option.some.inj e
      have := R' b h3; simp only [IntRow.chance]; linarith
  | running a =>
    refine ⟨L a (hl a rfl), ?_⟩
    rintro (⟨a', e, h3⟩ | ⟨b', e, h3⟩)
    · obtain rfl : a = a' := Option.some.inj e
      exact L' a h3
    · exact absurd e (by simp [Known.right])
  | found b =>
    refine ⟨sub_le_sub_left (R b (hr b rfl)) 1, ?_⟩
    rintro (⟨a', e, h3⟩ | ⟨b', e, h3⟩)
    · exact absurd e (by simp [Known.left])
    · obtain rfl : b = b' := Option.some.inj e
      exact sub_lt_sub_left (R' b h3) 1

/-- The size of a part: at most minus the left end, and at most the right end. -/
lemma part_size (r : IntRow p m) (hn : 0 < r.n) (x : Par p m) (hx : ends r x ∈ r.known.fine) :
    (∀ a, r.known.left = some a → r.known.part r.n (ends r x) ≤ -(r.n * (x.2 a + x.1 ⬝ᵥ r.z))) ∧ ∀ b, r.known.right = some b → r.known.part r.n (ends r x) ≤ r.n * (x.2 b + x.1 ⬝ᵥ r.z) := by
  rw [part_eq]
  have hc := (chance_pos_iff r x).2 hx
  have left : ∀ a, r.chance x ≤ lives (x.2 a) (x.1 ⬝ᵥ r.z) → r.n * log (r.chance x) ≤ -(r.n * (x.2 a + x.1 ⬝ᵥ r.z)) := fun a h => by
    have := log_le_log hc h
    rw [lives_eq, log_exp] at this
    nlinarith [add_one_le_exp (x.2 a + x.1 ⬝ᵥ r.z)]
  have right : ∀ b, r.chance x ≤ 1 - lives (x.2 b) (x.1 ⬝ᵥ r.z) → r.n * log (r.chance x) ≤ r.n * (x.2 b + x.1 ⬝ᵥ r.z) := fun b h => by
    have h1 : r.chance x ≤ exp (x.2 b + x.1 ⬝ᵥ r.z) := h.trans (by rw [lives_eq]; linarith [add_one_le_exp (-exp (x.2 b + x.1 ⬝ᵥ r.z))])
    have := log_le_log hc h1
    rw [log_exp] at this
    exact mul_le_mul_of_nonneg_left this hn.le
  have le1 : ∀ t e, lives t e ≤ 1 := fun t e => exp_le_one_iff.2 (neg_nonpos.2 (mul_pos (exp_pos _) (exp_pos _)).le)
  have ge0 : ∀ t e, 0 < lives t e := fun t e => exp_pos _
  obtain ⟨k, z, n⟩ := r
  cases k with
  | between a b h =>
    refine ⟨fun a' e => ?_, fun b' e => ?_⟩
    · obtain rfl : a = a' := Option.some.inj e
      exact left a (sub_le_self _ (ge0 _ _).le)
    · obtain rfl : b = b' := Option.some.inj e
      exact right b (sub_le_sub_right (le1 _ _) _)
  | running a =>
    refine ⟨fun a' e => ?_, fun b' e => absurd e (by simp [Known.right])⟩
    obtain rfl : a = a' := Option.some.inj e
    exact left a le_rfl
  | found b =>
    refine ⟨fun a' e => absurd e (by simp [Known.left]), fun b' e => ?_⟩
    obtain rfl : b = b' := Option.some.inj e
    exact right b le_rfl

/-- A direction that goes against a row takes the log-likelihood to minus infinity. -/
lemma falls_against {D : ι → IntRow p m} (hD : ∀ i, 0 < (D i).n) (x : Par p m) {w : Par p m} {i : ι} (h : (∃ a, (D i).known.left = some a ∧ 0 < w.2 a + w.1 ⬝ᵥ (D i).z) ∨ ∃ b, (D i).known.right = some b ∧ w.2 b + w.1 ⬝ᵥ (D i).z < 0) :
    Falls (all D) (FineU D) (total D) x w := by
  refine falls_of_part (F := fun i (u : ι → ℝ × ℝ) => (D i).known.part (D i).n (u i)) (fun i u hu => part_nonpos _ (hD i) _ hu) i fun t => ?_
  have lin : ∀ a (s : ℝ), (x + s • w).2 a + (x + s • w).1 ⬝ᵥ (D i).z = (x.2 a + x.1 ⬝ᵥ (D i).z) + (w.2 a + w.1 ⬝ᵥ (D i).z) * s := fun a s => by
    simp only [Prod.snd_add, Prod.smul_snd, Prod.fst_add, Prod.smul_fst, Pi.add_apply, Pi.smul_apply, smul_eq_mul, add_dotProduct, smul_dotProduct]; ring
  rcases h with ⟨a, ha, hw⟩ | ⟨b, hb, hw⟩
  · have h1 : Filter.Tendsto (fun s : ℝ => (D i).n * ((x.2 a + x.1 ⬝ᵥ (D i).z) + (w.2 a + w.1 ⬝ᵥ (D i).z) * s)) Filter.atTop Filter.atTop :=
      (Filter.tendsto_atTop_add_const_left _ _ (Filter.tendsto_id.const_mul_atTop hw)).const_mul_atTop (hD i)
    filter_upwards [h1.eventually_gt_atTop (-t)] with s hs hU
    have := (part_size (D i) (hD i) (x + s • w) hU).1 a ha
    rw [lin] at this
    exact this.trans_lt (by linarith)
  · have h1 : Filter.Tendsto (fun s : ℝ => (D i).n * ((x.2 b + x.1 ⬝ᵥ (D i).z) + (w.2 b + w.1 ⬝ᵥ (D i).z) * s)) Filter.atTop Filter.atBot :=
      (Filter.tendsto_atBot_add_const_left _ _ (Filter.tendsto_id.const_mul_atTop_of_neg hw)).const_mul_atBot (hD i)
    filter_upwards [h1.eventually_lt_atBot t] with s hs hU
    have := (part_size (D i) (hD i) (x + s • w) hU).2 b hb
    rw [lin] at this
    exact this.trans_lt hs

omit [Fintype ι] in
lemma all_zero_iff (D : ι → IntRow p m) (w : Par p m) :
    all D w = 0 ↔ ∀ i, (∀ a, (D i).known.left = some a → w.2 a + w.1 ⬝ᵥ (D i).z = 0) ∧ ∀ b, (D i).known.right = some b → w.2 b + w.1 ⬝ᵥ (D i).z = 0 := by
  rw [funext_iff]
  refine forall_congr' fun i => ?_
  show ends (D i) w = 0 ↔ _
  generalize D i = r
  obtain ⟨k, z, n⟩ := r
  cases k <;> simp [ends, Known.left, Known.right, Prod.ext_iff]

/-- A baseline to start from. -/
def start0 : Par p m := (0, fun k => (k : ℝ))

omit [Fintype ι] in
lemma start_fine (D : ι → IntRow p m) : Fine D start0 := by
  refine ⟨fun a b h => by simpa [start0] using h, fun i => ?_⟩
  rw [chance_pos_iff]
  generalize D i = r
  obtain ⟨k, z, n⟩ := r
  cases k with
  | between a b h => simpa [ends, Known.fine, start0] using h
  | running a => trivial
  | found b => trivial

lemma open_falls {D : ι → IntRow p m} (hD : ∀ i, 0 < (D i).n) (hno : ¬∃ d g, Strictly D d g) {w : Par p m} (hw0 : all D w ≠ 0) (hw : ∀ i, 0 ≤ order i w) :
    ∃ x ∈ Poly (order (p := p) (m := m)) 0, all D x ∈ FineU D ∧ Falls (all D) (FineU D) (total D) x w := by
  refine ⟨start0, (order_iff _).2 (start_fine D).1, (fine_iff D _).2 (start_fine D).2, ?_⟩
  by_contra hf
  have mono : Monotone w.2 := (order_iff w).1 hw
  have sep : Separates D w.1 w.2 := ⟨mono, fun i => ⟨fun a ha => not_lt.1 fun h => hf (falls_against hD _ (.inl ⟨a, ha, h⟩)), fun b hb => not_lt.1 fun h => hf (falls_against hD _ (.inr ⟨b, hb, h⟩))⟩⟩
  refine hw0 ((all_zero_iff D w).2 fun i => ⟨fun a ha => ?_, fun b hb => ?_⟩)
  · by_contra h; exact hno ⟨_, _, sep, i, .inl ⟨a, ha, lt_of_le_of_ne ((sep.2 i).1 a ha) h⟩⟩
  · by_contra h; exact hno ⟨_, _, sep, i, .inr ⟨b, hb, lt_of_le_of_ne ((sep.2 i).2 b hb) (Ne.symm h)⟩⟩

/-! ## Theorem 1 -/

/-- **Theorem 1** of semiparametric.rst, existence: there is a best answer exactly if no direction separates strictly. -/
theorem intervals_best_iff {D : ι → IntRow p m} (hD : ∀ i, 0 < (D i).n) : (∃ x, BestInt D x) ↔ ¬∃ d g, Strictly D d g := by
  constructor
  · rintro ⟨x, hx, best⟩ ⟨d, g, ⟨mono, sep⟩, i, hi⟩
    have grow := fun i => chance_grows (D i) x (d, g) (sep i).1 (sep i).2
    have hy : Fine D (x + (d, g)) := ⟨hx.1.add mono, fun i => (hx.2 i).trans_le (grow i).1⟩
    refine absurd (best _ hy) (not_le.2 (sum_lt_sum (fun i _ => mul_le_mul_of_nonneg_left (log_le_log (hx.2 i) (grow i).1) (hD i).le) ⟨i, mem_univ i, ?_⟩))
    exact mul_lt_mul_of_pos_left (log_lt_log (hx.2 i) ((grow i).2 hi)) (hD i)
  · intro hno
    obtain ⟨x, hx⟩ := lemmaA_exists (total_strict hD).concaveOn (total_closed hD) (A := order (p := p) (m := m)) (b := 0) (M := all D)
      ⟨start0, (order_iff _).2 (start_fine D).1, (fine_iff D _).2 (start_fine D).2⟩ fun w hw hMw => open_falls hD hno hMw hw
    exact ⟨x, (best_iff D x).2 hx⟩

/-- **Theorem 1** of semiparametric.rst: every best answer gives every row the same chance. -/
theorem intervals_same_chance {D : ι → IntRow p m} (hD : ∀ i, 0 < (D i).n) {x y : Par p m} (hx : BestInt D x) (hy : BestInt D y) (i : ι) : (D i).chance x = (D i).chance y := by
  have h := congrFun (lemmaA_same (total_strict hD) ((best_iff D x).1 hx) ((best_iff D y).1 hy)) i
  have h1 := congrArg ((D i).known.part (D i).n) h
  change (D i).known.part (D i).n (ends (D i) x) = (D i).known.part (D i).n (ends (D i) y) at h1
  rw [part_eq, part_eq] at h1
  exact log_injOn_pos (hx.1.2 i) (hy.1.2 i) (mul_left_cancel₀ (hD i).ne' h1)

omit [Fintype ι] in
lemma all_inj {D : ι → IntRow p m} (hr : ∀ k, ∃ i, (D i).known.right = some k) (hl : ∀ d, Level D d → d = 0) (w : Par p m)
    (h : ∀ i, (∀ a, (D i).known.left = some a → w.2 a + w.1 ⬝ᵥ (D i).z = 0) ∧ ∀ b, (D i).known.right = some b → w.2 b + w.1 ⬝ᵥ (D i).z = 0) : w = 0 := by
  have hd : w.1 = 0 := hl _ ⟨w.2, h⟩
  refine Prod.ext hd (funext fun k => ?_)
  obtain ⟨i, hi⟩ := hr k
  have := (h i).2 k hi
  rw [hd, zero_dotProduct, add_zero] at this; exact this

/-- **Theorem 1** of semiparametric.rst: there is one best answer at most, if no direction but 0 is level. -/
theorem intervals_one_best {D : ι → IntRow p m} (hD : Legal D) (hl : ∀ d, Level D d → d = 0) {x y : Par p m} (hx : BestInt D x) (hy : BestInt D y) : x = y :=
  lemmaA_one (total_strict hD.pos) (fun w hw => all_inj hD.right hl w ((all_zero_iff D w).1 hw)) ((best_iff D x).1 hx) ((best_iff D y).1 hy)

/-- **Theorem 1** of semiparametric.rst: there is no lower peak. A point from which the log-likelihood rises in no direction within the order is a best answer; it is enough that towards every other point it is not higher at some places as near as one likes. -/
theorem intervals_no_lower_peak {D : ι → IntRow p m} (hD : ∀ i, 0 < (D i).n) {x : Par p m} (hx : Fine D x) (flat : ∀ y, Fine D y → ∃ᶠ t in nhdsWithin (0:ℝ) (Set.Ioi 0), intLik D (x + t • (y - x)) ≤ intLik D x) : BestInt D x := by
  refine ⟨hx, fun y hy => ?_⟩
  by_contra h
  push Not at h
  obtain ⟨t, ht, h1⟩ := ((flat y hy).and_eventually (Ioo_mem_nhdsGT one_pos)).exists
  have e : (1 - t) • all D x + t • all D y = all D (x + t • (y - x)) := by rw [← map_smul, ← map_smul, ← map_add]; congr 1; module
  have h2 := (total_strict hD).concaveOn.2 ((fine_iff D x).2 hx.2) ((fine_iff D y).2 hy.2) (by linarith [h1.2] : 0 ≤ 1 - t) h1.1.le (by ring)
  rw [e] at h2
  simp only [total_eq, smul_eq_mul] at h2
  nlinarith [h1.1]

/-- The parameters as a list of numbers, with the usual distance. -/
abbrev Nums (p m : ℕ) := EuclideanSpace ℝ (Fin p ⊕ Fin m)

/-- The coefficients and the baseline of the list. -/
noncomputable def par : Nums p m →ₗ[ℝ] Par p m where
  toFun x := (fun i => x (.inl i), fun k => x (.inr k))
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

lemma par_inj {w : Nums p m} (h : par w = 0) : w = 0 := by
  ext j
  cases j with
  | inl i => exact congrFun (congrArg Prod.fst h) i
  | inr k => exact congrFun (congrArg Prod.snd h) k

lemma par_onto (y : Par p m) : ∃ x : Nums p m, par x = y := ⟨WithLp.toLp 2 (Sum.elim y.1 y.2), rfl⟩

/-- **Theorem 1** of semiparametric.rst, the climb: if no direction separates strictly and none but 0 is level, the climb of Lemma B, in the coefficients and the logs of the baseline, tends to the best answer from any start. -/
theorem intervals_climb {D : ι → IntRow p m} (hD : Legal D) (hno : ¬∃ d g, Strictly D d g) (hl : ∀ d, Level D d → d = 0) {x₀ : Nums p m} (h0 : Fine D (par x₀)) :
    ∃ a, BestInt D (par a) ∧ ∀ x : ℕ → Nums p m, x 0 = x₀ →
      (∀ k, SemiparametricClimb.Step (Poly (fun k => (order k).comp par) 0) {x | ∀ i, 0 < (D i).chance (par x)} (fun x => total D (all D (par x))) (slopeAt ((all D).comp par) (total D)) (x k) (x (k + 1))) →
      Filter.Tendsto x Filter.atTop (nhds a) := by
  have inj : ∀ w : Nums p m, ((all D).comp par) w = 0 → w = 0 := fun w hw => par_inj (all_inj hD.right hl _ ((all_zero_iff D _).1 hw))
  obtain ⟨a, h1, h2, -⟩ := climb_arrives (A := fun k => (order k).comp par) (b := 0) (M := (all D).comp par) (total_strict hD.pos) (total_closed hD.pos) (fineU_open D) (total_smooth D) inj (fun w hw0 hw => by
      obtain ⟨x, a1, a2, a3⟩ := open_falls hD.pos hno (w := par w) (fun h => hw0 (inj w h)) hw
      obtain ⟨y, rfl⟩ := par_onto x
      exact ⟨y, a1, a2, a3⟩) (x₀ := x₀) ((order_iff (par x₀)).2 h0.1) ((fine_iff D _).2 h0.2)
  refine ⟨a, (best_iff D _).2 ⟨h1.1, h1.2.1, fun y hy hyU => ?_⟩, fun x hx0 hx => h2 x hx0 fun k => ?_⟩
  · obtain ⟨y, rfl⟩ := par_onto y
    exact h1.2.2 y hy hyU
  · have e : {x | ∀ i, 0 < (D i).chance (par x)} = ((all D).comp par) ⁻¹' (FineU D) := by ext x; exact (fine_iff D (par x)).symm
    have := hx k; rw [e] at this; exact this

/-! ## Lemma C and the corollary -/

/-- **Lemma C** of semiparametric.rst: a direction separates exactly if `v i ≥ v j` whenever unit `i` is known to have failed by an age at which unit `j` is known to have been running. -/
theorem separates_iff {D : ι → IntRow p m} (hr : ∀ k, ∃ i, (D i).known.right = some k) (d : Fin p → ℝ) :
    (∃ g, Separates D d g) ↔ ∀ i j a b, (D i).known.right = some b → (D j).known.left = some a → b ≤ a → d ⬝ᵥ (D j).z ≤ d ⬝ᵥ (D i).z := by
  classical
  constructor
  · rintro ⟨g, mono, sep⟩ i j a b hb ha hab
    have h1 := (sep i).2 b hb; have h2 := (sep j).1 a ha; have h3 := mono hab
    linarith
  · intro h
    set T : Fin m → Finset ι := fun k => univ.filter fun i => ∃ b, (D i).known.right = some b ∧ b ≤ k
    have ne : ∀ k, (T k).Nonempty := fun k => by obtain ⟨i, hi⟩ := hr k; exact ⟨i, mem_filter.2 ⟨mem_univ _, k, hi, le_rfl⟩⟩
    refine ⟨fun k => (T k).sup' (ne k) fun i => -(d ⬝ᵥ (D i).z), fun k l hkl => ?_, fun i => ⟨fun a ha => ?_, fun b hb => ?_⟩⟩
    · refine sup'_mono _ (fun i hi => ?_) (ne k)
      obtain ⟨b, h1, h2⟩ := (mem_filter.1 hi).2
      exact mem_filter.2 ⟨mem_univ _, b, h1, h2.trans hkl⟩
    · have : (T a).sup' (ne a) (fun i => -(d ⬝ᵥ (D i).z)) ≤ -(d ⬝ᵥ (D i).z) := sup'_le _ _ fun j hj => by
        obtain ⟨b, h1, h2⟩ := (mem_filter.1 hj).2
        exact neg_le_neg (h j i a b h1 ha h2)
      linarith
    · have := le_sup' (fun i => -(d ⬝ᵥ (D i).z)) (show i ∈ T b from mem_filter.2 ⟨mem_univ _, b, hb, le_rfl⟩)
      linarith

/-- **The corollary** to Theorem 1 of semiparametric.rst: let covariate `c` have the same value in every two units that are compared. Then from any parameters, and to any value of its coefficient, there are parameters with the other coefficients as they were and no row's chance lower. So the best over the rest is the same with
any value of it. -/
theorem intervals_drops_out {D : ι → IntRow p m} (hn : ∀ i, 0 ≤ (D i).n) (hr : ∀ k, ∃ i, (D i).known.right = some k) {c : Fin p}
    (same : ∀ i j a b, (D i).known.right = some b → (D j).known.left = some a → b ≤ a → (D i).z c = (D j).z c) {x : Par p m} (hx : Fine D x) (s : ℝ) :
    ∃ y, Fine D y ∧ y.1 = Function.update x.1 c s ∧ (∀ i, (D i).chance x ≤ (D i).chance y) ∧ intLik D x ≤ intLik D y := by
  obtain ⟨d, hd⟩ : ∃ d : Fin p → ℝ, d = Pi.single c (s - x.1 c) := ⟨_, rfl⟩
  obtain ⟨g, mono, sep⟩ := (separates_iff hr d).2 fun i j a b h1 h2 h3 => by rw [hd, single_dotProduct, single_dotProduct, same i j a b h1 h2 h3]
  obtain ⟨w, hw1, hw2⟩ : ∃ w : Par p m, w.1 = d ∧ w.2 = g := ⟨(d, g), rfl, rfl⟩
  have grow : ∀ i, (D i).chance x ≤ (D i).chance (x + w) := fun i => (chance_grows (D i) x w (by rw [hw1, hw2]; exact (sep i).1) (by rw [hw1, hw2]; exact (sep i).2)).1
  have hy : Fine D (x + w) := ⟨by rw [Prod.snd_add, hw2]; exact hx.1.add mono, fun i => (hx.2 i).trans_le (grow i)⟩
  refine ⟨x + w, hy, ?_, grow, sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (log_le_log (hx.2 i) (grow i)) (hn i)⟩
  rw [Prod.fst_add, hw1, hd]
  funext i
  by_cases h : i = c
  · subst h; simp
  · simp [h]

#print axioms intervals_best_iff
#print axioms intervals_same_chance
#print axioms intervals_one_best
#print axioms intervals_no_lower_peak
#print axioms intervals_climb
#print axioms separates_iff
#print axioms intervals_drops_out

end Surpyval.SemiparametricIntervals
