import SurpyvalProofs.CoxExact

/-!
# The partial likelihood of rows, and its best answers

`docs/proofs/cox.rst`, Theorems 1 and 2 and Lemma E for the likelihood itself: rows with covariates, a stratum, an age
from which and an age up to which they are watched, and failures; four ways of ties; weights. A count of `n` is `n` equal
rows. What Theorem 2 says of a function is the structure `Answers`; `answers_of_terms` gives it for every sum of terms of
events, which is also Theorem 4 (`CoxFits.lean`).
-/

open Real Set Filter Topology Matrix
open Surpyval.CoxHill Surpyval.CoxLogSum Surpyval.CoxEvents Surpyval.CoxExact

namespace Surpyval.CoxRows

variable {ι κ : Type*} [DecidableEq ι] {p : ℕ}

/-- The linear predictor `β' z` as a function of `β`. -/
noncomputable def lp (z : Fin p → ℝ) : (Fin p → ℝ) →L[ℝ] ℝ := ∑ j, z j • ContinuousLinearMap.proj j

lemma lp_apply (z b : Fin p → ℝ) : lp z b = z ⬝ᵥ b := by simp [lp, dotProduct]

/-! ## The four ways of ties -/

/-- The four ways of handling ties. -/
inductive Ties
  | breslow | efron | kalbfleischPrentice | exact

/-- The term of an event. The last two are without weights. -/
noncomputable def tieTerm (ties : Ties) (z : ι → Fin p → ℝ) (w : ι → ℝ) (e : Event ι) : (Fin p → ℝ) → ℝ :=
  match ties with
  | .breslow => breslow (fun i => lp (z i)) e w
  | .efron => efron (fun i => lp (z i)) e w
  | .kalbfleischPrentice => kalbfleischPrentice (fun i => lp (z i)) e
  | .exact => exactTies (fun i => lp (z i)) e

/-- `v` is level at the event. -/
def LevelAt (ties : Ties) (e : Event ι) (v : ι → ℝ) : Prop :=
  match ties with
  | .breslow | .efron => ∀ i ∈ e.R, ∀ j ∈ e.R, v i = v j
  | .kalbfleischPrentice | .exact => e.S = ∅ ∨ ∀ i ∈ e.R, ∀ j ∈ e.R, v i = v j

/-- `v` never falls at the event. -/
def NeverFallsAt (ties : Ties) (e : Event ι) (v : ι → ℝ) : Prop :=
  match ties with
  | .breslow | .efron => (∀ i ∈ e.D, ∀ j ∈ e.D, v i = v j) ∧ ∀ i ∈ e.D, ∀ j ∈ e.S, v j ≤ v i
  | .kalbfleischPrentice | .exact => ∀ i ∈ e.D, ∀ j ∈ e.S, v j ≤ v i

/-- `d` is level at every event. -/
def Level (ties : Ties) (e : κ → Event ι) (z : ι → Fin p → ℝ) (d : Fin p → ℝ) : Prop :=
  ∀ k, LevelAt ties (e k) fun i => z i ⬝ᵥ d

/-- `d` never falls at any event. -/
def NeverFalls (ties : Ties) (e : κ → Event ι) (z : ι → Fin p → ℝ) (d : Fin p → ℝ) : Prop :=
  ∀ k, NeverFallsAt ties (e k) fun i => z i ⬝ᵥ d

/-- the level directions of an event as a linear space -/
noncomputable def levelSpace (ties : Ties) (z : ι → Fin p → ℝ) (e : Event ι) : Submodule ℝ (Fin p → ℝ) :=
  match ties with
  | .breslow | .efron => levelB (fun i => lp (z i)) e
  | .kalbfleischPrentice | .exact => levelK (fun i => lp (z i)) e

lemma mem_levelSpace {ties : Ties} {z : ι → Fin p → ℝ} {e : Event ι} {d : Fin p → ℝ} :
    d ∈ levelSpace ties z e ↔ LevelAt ties e fun i => z i ⬝ᵥ d := by
  cases ties <;> simp only [levelSpace, LevelAt, mem_levelK, levelB, ← lp_apply] <;> rfl

lemma never_iff {ties : Ties} {z : ι → Fin p → ℝ} {e : Event ι} {d : Fin p → ℝ} :
    d ∈ (match ties with
      | .breslow | .efron => neverB (fun i => lp (z i)) e
      | .kalbfleischPrentice | .exact => neverK (fun i => lp (z i)) e : Set (Fin p → ℝ)) ↔
      NeverFallsAt ties e fun i => z i ⬝ᵥ d := by
  cases ties <;> simp only [NeverFallsAt, mem_neverB, ← lp_apply] <;> rfl

/-- **Theorem 1** and **Lemma E** of cox.rst for one event and each way of ties: `Term` says that the term is continuous,
does not change along a level direction, has a second derivative below 0 everywhere along any other, does not fall along one
that never falls, goes to `-∞` along any other, and has an upper bound. -/
theorem tie_term {ties : Ties} {z : ι → Fin p → ℝ} {w : ι → ℝ} {e : Event ι} (hw : ∀ i ∈ e.R, 0 < w i) :
    Term (tieTerm ties z w e) (levelSpace ties z e) {d | NeverFallsAt ties e fun i => z i ⬝ᵥ d} := by
  have h : {d | NeverFallsAt ties e fun i => z i ⬝ᵥ d} = (match ties with
      | .breslow | .efron => neverB (fun i => lp (z i)) e
      | .kalbfleischPrentice | .exact => neverK (fun i => lp (z i)) e : Set (Fin p → ℝ)) :=
    Set.ext fun d => never_iff.symm
  rw [h]
  cases ties
  · exact breslow_is_term hw
  · exact efron_is_term hw
  · exact kp_is_term
  · exact exact_is_term

/-! ## What Theorem 2 says -/

/-- What Theorem 2 of cox.rst says of a function `F` of the coefficients, with `level` and `never` for its directions. -/
structure Answers (F : (Fin p → ℝ) → ℝ) (level never : (Fin p → ℝ) → Prop) : Prop where
  /-- there is a best answer exactly if every direction that never falls is level -/
  some_iff : (∃ b, Best F b) ↔ ∀ d, never d → level d
  /-- the best answers are one of them plus all level directions -/
  all : ∀ b, Best F b → ∀ y, Best F y ↔ level (y - b)
  /-- where there is one, it is the only one exactly if only 0 is level -/
  one : (∃ b, Best F b) → ((∃! b, Best F b) ↔ ∀ d, level d → d = 0)
  /-- if not there is none, and `F` rises for ever along each direction that never falls and is not level, from any place -/
  runs : ∀ d, never d → ¬level d → (¬∃ b, Best F b) ∧ ∀ y, StrictMono fun t : ℝ => F (y + t • d)

/-- a term has it -/
lemma answers_of_term {F : (Fin p → ℝ) → ℝ} {L : Submodule ℝ (Fin p → ℝ)} {N : Set (Fin p → ℝ)} (h : Term F L N) :
    Answers F (fun d => d ∈ L) (fun d => d ∈ N) where
  some_iff := h.best_iff
  all b hb y := by
    rw [h.best_all hb]
    exact ⟨by rintro ⟨d, hd, rfl⟩; simpa using hd, fun hd => ⟨y - b, hd, by abel⟩⟩
  one hex := by rw [h.best_one hex, Submodule.eq_bot_iff]
  runs d hd hn := h.best_none hd hn

variable [Fintype κ]

/-- A sum of terms, one for each event, is a term for the directions that are level, or never fall, at every event. -/
lemma terms_sum {ties : Ties} {e : κ → Event ι} {z : ι → Fin p → ℝ} {f : κ → (Fin p → ℝ) → ℝ}
    (h : ∀ k, Term (f k) (levelSpace ties z (e k)) {d | NeverFallsAt ties (e k) fun i => z i ⬝ᵥ d}) :
    Term (fun b => ∑ k, f k b) (⨅ k, levelSpace ties z (e k)) {d | NeverFalls ties e z d} := Term.sum h

lemma level_iff {ties : Ties} {e : κ → Event ι} {z : ι → Fin p → ℝ} {d : Fin p → ℝ} :
    d ∈ ⨅ k, levelSpace ties z (e k) ↔ Level ties e z d := by
  rw [Submodule.mem_iInf]; exact forall_congr' fun k => mem_levelSpace

/-- **Theorem 2** of cox.rst for any sum of terms, one for each event. -/
theorem answers_of_terms {ties : Ties} {e : κ → Event ι} {z : ι → Fin p → ℝ} {f : κ → (Fin p → ℝ) → ℝ}
    (h : ∀ k, Term (f k) (levelSpace ties z (e k)) {d | NeverFallsAt ties (e k) fun i => z i ⬝ᵥ d}) :
    Answers (fun b => ∑ k, f k b) (Level ties e z) (NeverFalls ties e z) := by
  have h1 := answers_of_term (terms_sum h)
  have h2 : (fun d => d ∈ ⨅ k, levelSpace ties z (e k)) = Level ties e z := funext fun d => propext level_iff
  rw [h2] at h1
  exact h1

/-! ## Rows -/

/-- Rows: covariates, a stratum, watched after `start` and up to `age`, where a row fails or still runs. -/
structure Rows (ι σ : Type*) (p : ℕ) where
  /-- the covariates -/
  z : ι → Fin p → ℝ
  /-- the stratum -/
  stratum : ι → σ
  /-- the row is watched after this age -/
  start : ι → ℝ
  /-- and up to this one -/
  age : ι → ℝ
  /-- it failed there -/
  failed : ι → Prop
  /-- it was watched for some time -/
  legal : ∀ i, start i < age i

namespace Rows
variable {σ : Type*} [Fintype ι] (r : Rows ι σ p)

open Classical in
/-- The events: each stratum with each age at which something failed in it. -/
noncomputable def events : Finset (σ × ℝ) := (Finset.univ.filter r.failed).image fun i => (r.stratum i, r.age i)

open Classical in
/-- The rows of the stratum that fail at the age. -/
noncomputable def deaths (g : σ × ℝ) : Finset ι :=
  Finset.univ.filter fun i => r.stratum i = g.1 ∧ r.failed i ∧ r.age i = g.2

open Classical in
/-- The rows at risk there: `start < t ≤ age`. -/
noncomputable def atRisk (g : σ × ℝ) : Finset ι :=
  Finset.univ.filter fun i => r.stratum i = g.1 ∧ r.start i < g.2 ∧ g.2 ≤ r.age i

/-- The event with its deaths and its survivors, which are the others at risk. -/
noncomputable def event (g : r.events) : Event ι where
  D := r.deaths g
  S := r.atRisk g \ r.deaths g
  some := by
    classical
    obtain ⟨g, hg⟩ := g
    obtain ⟨i, hi, rfl⟩ := Finset.mem_image.mp hg
    exact ⟨i, by simpa [deaths] using hi⟩
  apart := Finset.disjoint_sdiff

lemma deaths_sub (g : σ × ℝ) : r.deaths g ⊆ r.atRisk g := by
  intro i hi
  simp only [deaths, atRisk, Finset.mem_filter, Finset.mem_univ, true_and] at hi ⊢
  exact ⟨hi.1, hi.2.2 ▸ r.legal i, hi.2.2.ge⟩

/-- the risk set is that of the page -/
lemma event_R (g : r.events) : (r.event g).R = r.atRisk g :=
  Finset.union_sdiff_of_subset (r.deaths_sub g)

lemma mem_events {g : σ × ℝ} : g ∈ r.events ↔ ∃ i, r.failed i ∧ (r.stratum i, r.age i) = g := by
  classical
  unfold events; rw [Finset.mem_image]; simp [Finset.mem_filter]

variable {r} in
lemma mem_D {g : r.events} {i : ι} : i ∈ (r.event g).D ↔ r.stratum i = g.1.1 ∧ r.failed i ∧ r.age i = g.1.2 := by
  change i ∈ r.deaths g ↔ _; simp [deaths]

variable {r} in
lemma mem_R {g : r.events} {i : ι} :
    i ∈ (r.event g).R ↔ r.stratum i = g.1.1 ∧ r.start i < g.1.2 ∧ g.1.2 ≤ r.age i := by
  rw [event_R]; simp [atRisk]

variable {r} in
lemma mem_S {g : r.events} {i : ι} : i ∈ (r.event g).S ↔ i ∈ (r.event g).R ∧ i ∉ (r.event g).D := by
  rw [event_R]; exact Finset.mem_sdiff

/-- The log partial likelihood. -/
noncomputable def logLik (ties : Ties) (w : ι → ℝ) (b : Fin p → ℝ) : ℝ :=
  ∑ g : r.events, tieTerm ties r.z w (r.event g) b

variable {r} {w : ι → ℝ} (ties : Ties)

lemma is_term (hw : ∀ i, 0 < w i) : Term (r.logLik ties w) (⨅ g, levelSpace ties r.z (r.event g))
    {d | NeverFalls ties r.event r.z d} := terms_sum fun _ => tie_term fun i _ => hw i

/-- **Theorem 1** of cox.rst: the log partial likelihood is concave, for every way of ties. -/
theorem cox_concave (hw : ∀ i, 0 < w i) : ConcaveOn ℝ univ (r.logLik ties w) := (is_term ties hw).concave

omit [Fintype ι] in
/-- **Theorem 1** of cox.rst, one event: along a direction that is level there its term does not change, and along any other
the second derivative of the term is below 0 everywhere. -/
theorem cox_level_or_bends {e : Event ι} {z : ι → Fin p → ℝ} (hw : ∀ i, 0 < w i) (d y : Fin p → ℝ) :
    (LevelAt ties e (fun i => z i ⬝ᵥ d) → ∀ t : ℝ, tieTerm ties z w e (y + t • d) = tieTerm ties z w e y) ∧
    (¬LevelAt ties e (fun i => z i ⬝ᵥ d) → ∃ f1 f2 : ℝ → ℝ, ∀ t : ℝ,
      HasDerivAt (fun t : ℝ => tieTerm ties z w e (y + t • d)) (f1 t) t ∧ HasDerivAt f1 (f2 t) t ∧ f2 t < 0) := by
  have h := tie_term (ties := ties) (z := z) (e := e) fun i _ => hw i
  exact ⟨fun hd t => h.stays_line (mem_levelSpace.mpr hd) y t, fun hd => h.bends d (fun h1 => hd (mem_levelSpace.mp h1)) y⟩

omit [Fintype ι] in
/-- **Lemma E** of cox.rst: along a direction that never falls at an event the term does not fall, along any other it goes to
`-∞`, and it has an upper bound that does not depend on the coefficients. -/
theorem cox_rises_or_falls {e : Event ι} {z : ι → Fin p → ℝ} (hw : ∀ i, 0 < w i) :
    (∀ d y, NeverFallsAt ties e (fun i => z i ⬝ᵥ d) → Monotone fun t : ℝ => tieTerm ties z w e (y + t • d)) ∧
    (∀ d y, ¬NeverFallsAt ties e (fun i => z i ⬝ᵥ d) →
      Tendsto (fun t : ℝ => tieTerm ties z w e (y + t • d)) atTop atBot) ∧
    ∃ M, ∀ b, tieTerm ties z w e b ≤ M := by
  have h := tie_term (ties := ties) (z := z) (e := e) fun i _ => hw i
  exact ⟨fun d y hd => h.rises d hd y, fun d y hd => h.falls d hd y, h.above⟩

/-- **Theorem 2** of cox.rst: when the partial likelihood of rows has a best answer, which are the best answers, when there is
only one, and that it rises for ever if there is none. -/
theorem cox_best_answers (hw : ∀ i, 0 < w i) :
    Answers (r.logLik ties w) (Level ties r.event r.z) (NeverFalls ties r.event r.z) :=
  answers_of_terms fun _ => tie_term fun i _ => hw i

end Rows

/-! ## The level directions -/

omit [Fintype κ] in
/-- "`L` is a linear space and lies in `N`" of cox.rst. -/
theorem cox_level_space (ties : Ties) (e : κ → Event ι) (z : ι → Fin p → ℝ) :
    (∃ L : Submodule ℝ (Fin p → ℝ), ∀ d, d ∈ L ↔ Level ties e z d) ∧ ∀ d, Level ties e z d → NeverFalls ties e z d := by
  refine ⟨⟨⨅ k, levelSpace ties z (e k), fun d => ?_⟩, fun d hd k => ?_⟩
  · rw [Submodule.mem_iInf]; exact forall_congr' fun k => mem_levelSpace
  · have h := tie_term (ties := ties) (z := z) (w := fun _ => 1) (e := e k) fun _ _ => one_pos
    exact h.level_never d (mem_levelSpace.mpr (hd k))

/-- A set of vectors spans the space exactly if only 0 is at right angles to all of them. -/
lemma span_iff (s : Set (Fin p → ℝ)) : Submodule.span ℝ s = ⊤ ↔ ∀ d, (∀ x ∈ s, x ⬝ᵥ d = 0) → d = 0 := by
  constructor
  · intro h d hd
    have h1 : ∀ x ∈ Submodule.span ℝ s, x ⬝ᵥ d = 0 := fun x hx => by
      induction hx using Submodule.span_induction with
      | mem x hx => exact hd x hx
      | zero => exact zero_dotProduct _
      | add x y _ _ hx hy => rw [add_dotProduct, hx, hy, add_zero]
      | smul c x _ hx => rw [smul_dotProduct, hx, smul_zero]
    exact dotProduct_self_eq_zero.mp (h1 d (h ▸ Submodule.mem_top))
  · intro h
    by_contra hne
    obtain ⟨f, hf0, hf⟩ := Submodule.exists_le_ker_of_lt_top _ (lt_top_iff_ne_top.mpr hne)
    refine hf0 (LinearMap.pi_ext' fun j => LinearMap.ext_ring ?_)
    have h1 : ∀ x : Fin p → ℝ, x ⬝ᵥ (fun j => f (Pi.single j 1)) = f x := fun x => by
      conv_rhs => rw [pi_eq_sum_univ' x, map_sum]
      simp only [map_smul, smul_eq_mul, dotProduct]
    have h2 := h (fun j => f (Pi.single j 1)) fun x hx => by
      rw [h1]; exact LinearMap.mem_ker.mp (hf (Submodule.subset_span hx))
    simpa using congrFun h2 j

omit [Fintype κ] in
/-- "`L = {0}` says ..." of cox.rst: only 0 is level exactly if the differences `z i - z j` of rows in one risk set (for the
last two ways of ties, of an event with a survivor), of all events together, span the space of the coefficients. -/
theorem cox_level_span (ties : Ties) (e : κ → Event ι) (z : ι → Fin p → ℝ) :
    (∀ d, Level ties e z d → d = 0) ↔ Submodule.span ℝ {x | ∃ k, (match ties with
      | .breslow | .efron => True
      | .kalbfleischPrentice | .exact => (e k).S ≠ ∅) ∧ ∃ i ∈ (e k).R, ∃ j ∈ (e k).R, x = z i - z j} = ⊤ := by
  rw [span_iff]
  refine forall_congr' fun d => imp_congr_left ?_
  have h1 : ∀ i j, z i ⬝ᵥ d = z j ⬝ᵥ d ↔ (z i - z j) ⬝ᵥ d = 0 := fun i j => by rw [sub_dotProduct, sub_eq_zero]
  cases ties <;> simp only [Level, LevelAt, h1, mem_ofPred_eq] <;> constructor
  all_goals first
    | (rintro h x ⟨k, -, i, hi, j, hj, rfl⟩; exact h k i hi j hj)
    | (intro h k i hi j hj; exact h _ ⟨k, trivial, i, hi, j, hj, rfl⟩)
    | (rintro h x ⟨k, hk, i, hi, j, hj, rfl⟩; exact (h k).resolve_left hk i hi j hj)
    | (intro h k; exact or_iff_not_imp_left.mpr fun hk i hi j hj => h _ ⟨k, hk, i, hi, j, hj, rfl⟩)

end Surpyval.CoxRows

#print axioms Surpyval.CoxRows.tie_term
#print axioms Surpyval.CoxRows.Rows.cox_concave
#print axioms Surpyval.CoxRows.Rows.cox_level_or_bends
#print axioms Surpyval.CoxRows.Rows.cox_rises_or_falls
#print axioms Surpyval.CoxRows.Rows.cox_best_answers
#print axioms Surpyval.CoxRows.cox_level_space
#print axioms Surpyval.CoxRows.cox_level_span
