import SurpyvalProofs.RowsTerms

/-!
# What may be done to the rows: Lemma 2, Theorem 2 and Theorem 6

`docs/proofs/rows.rst`. An `Entry` is a row that was taken, with its terms, its count `n` and its weight `w`. The log-likelihood
weighs it by `n k w`, with the one scale `k = ∑ n / ∑ n w` (`likelihood_weights`); without weights all `w` are 1, and so is `k`.
-/

open MeasureTheory Set

namespace Surpyval.RowsChanges

open RowsTerms

/-! ## Many rows -/

/-- A row that was taken. -/
structure Entry where
  terms : Terms
  n : ℝ
  w : ℝ

/-- The units, `∑ n`; the units by weight, `∑ n w`; and the scale of the weights. -/
noncomputable def units (D : List Entry) : ℝ := (D.map Entry.n).sum
noncomputable def heavy (D : List Entry) : ℝ := (D.map fun e => e.n * e.w).sum
noncomputable def scale (D : List Entry) : ℝ := units D / heavy D

/-- The log-likelihood of the rows. -/
noncomputable def ell (P : Measure EReal) (f : EReal → ℝ) (D : List Entry) : ℝ :=
  (D.map fun e => e.n * (scale D * e.w) * e.terms.value P f).sum

/-- **Lemma 2** of rows.rst, "many rows are refused if and only if one of them is", and the terms are those of each row: the data are
taken row by row. -/
theorem rows_taken (form : Form) (rows : List Typed) :
    (rows.mapM (take form) = none ↔ ∃ r ∈ rows, take form r = none) ∧
    ∀ ts, rows.mapM (take form) = some ts ↔ List.Forall₂ (fun r t => take form r = some t) rows ts := by
  constructor
  · induction rows with
    | nil => simp
    | cons r rows ih =>
      rw [List.mapM_cons]
      cases h : take form r with
      | none => simp [h]
      | some t =>
        cases h' : rows.mapM (take form) with
        | none => simp [h, ih.mp h']
        | some ts =>
          have : ¬∃ r ∈ rows, take form r = none := fun hc => by rw [ih.mpr hc] at h'; cases h'
          simpa [h] using this
  · induction rows with
    | nil => intro ts; simp [eq_comm]
    | cons r rows ih =>
      intro ts
      rw [List.mapM_cons]
      cases h : take form r with
      | none => cases ts <;> simp [h]
      | some t =>
        cases h' : rows.mapM (take form) with
        | none =>
          cases ts with
          | nil => simp
          | cons s ts => simp only [List.forall₂_cons, ← ih, h']; simp
        | some us =>
          cases ts with
          | nil => simp
          | cons s ts => simp only [List.forall₂_cons, ← ih, h', h]; simp

/-! ## Theorem 2 (a) -/

open Classical in
/-- How many units have the terms `t` and the weight `w`. -/
noncomputable def count (D : List Entry) (t : Terms) (w : ℝ) : ℝ :=
  (D.map fun e => if e.terms = t ∧ e.w = w then e.n else 0).sum

open Classical in
/-- A sum over units depends on how many there are of each kind only. -/
lemma sum_by_kind (D : List Entry) (g : Terms → ℝ → ℝ) (K : Finset (Terms × ℝ)) (hK : ∀ e ∈ D, (e.terms, e.w) ∈ K) :
    (D.map fun e => e.n * g e.terms e.w).sum = ∑ k ∈ K, count D k.1 k.2 * g k.1 k.2 := by
  induction D with
  | nil => simp [count]
  | cons e D ih =>
    have ih := ih fun e' h => hK e' (List.mem_cons_of_mem _ h)
    have he := hK e List.mem_cons_self
    simp only [List.map_cons, List.sum_cons, ih, count] at *
    simp only [add_mul, Finset.sum_add_distrib]
    congr 1
    rw [Finset.sum_eq_single_of_mem _ he]
    · simp
    · intro k _ hk
      have : ¬(e.terms = k.1 ∧ e.w = k.2) := fun h => hk (Prod.ext h.1.symm h.2.symm)
      simp [this]

open Classical in
lemma sum_same {D D' : List Entry} (h : ∀ t w, count D t w = count D' t w) (g : Terms → ℝ → ℝ) :
    (D.map fun e => e.n * g e.terms e.w).sum = (D'.map fun e => e.n * g e.terms e.w).sum := by
  set K := ((D ++ D').map fun e => (e.terms, e.w)).toFinset
  rw [sum_by_kind D g K fun e he => by simp only [K, List.mem_toFinset]; exact List.mem_map_of_mem (List.mem_append_left _ he),
    sum_by_kind D' g K fun e he => by simp only [K, List.mem_toFinset]; exact List.mem_map_of_mem (List.mem_append_right _ he)]
  exact Finset.sum_congr rfl fun k _ => by rw [h]

/-- **Theorem 2 (a)** of rows.rst, and the grouping in **Lemma 2**. If two data sets have as many units of each kind, that is with the
same ages, flag, window and weight, their log-likelihood is the same at every law. -/
theorem rows_same_units {D D' : List Entry} (h : ∀ t w, count D t w = count D' t w) (P : Measure EReal) (f : EReal → ℝ) :
    ell P f D = ell P f D' := by
  have e1 : units D = units D' := by simpa [units] using sum_same h fun _ _ => 1
  have e2 : heavy D = heavy D' := sum_same h fun _ w => w
  have e3 : scale D = scale D' := by rw [scale, scale, e1, e2]
  have := sum_same h fun t w => scale D * w * t.value P f
  simp only [ell, ← e3]
  simpa only [mul_assoc] using this

/-- (a) The order of the rows does not matter. -/
theorem rows_any_order {D D' : List Entry} (h : D.Perm D') (P : Measure EReal) (f : EReal → ℝ) : ell P f D = ell P f D' :=
  rows_same_units (fun _ _ => (h.map _).sum_eq) P f

/-- (a) Equal rows can be put together, with their counts added. -/
theorem rows_put_together (t : Terms) (n n' w : ℝ) (D : List Entry) (P : Measure EReal) (f : EReal → ℝ) :
    ell P f (⟨t, n, w⟩ :: ⟨t, n', w⟩ :: D) = ell P f (⟨t, n + n', w⟩ :: D) := by
  classical
  refine rows_same_units (fun t' w' => ?_) P f
  simp only [count, List.map_cons, List.sum_cons]
  split_ifs <;> ring

/-- (a) A row with the count `n` can be taken apart into `n` rows. -/
theorem rows_taken_apart (t : Terms) (n : ℕ) (w : ℝ) (D : List Entry) (P : Measure EReal) (f : EReal → ℝ) :
    ell P f (List.replicate n ⟨t, 1, w⟩ ++ D) = ell P f (⟨t, n, w⟩ :: D) := by
  classical
  refine rows_same_units (fun t' w' => ?_) P f
  simp only [count, List.map_append, List.sum_append, List.map_replicate, List.sum_replicate, List.map_cons, List.sum_cons]
  split_ifs <;> simp

/-! ## Theorem 2 (b) -/

/-- **Theorem 2 (b)**. A life can be cut into stays. A unit seen from `l` on that failed at `x`, or was running there, adds what one
running at `s`, entered at `l`, and one entered at `s` that failed at `x`, or was running there, add together. The two rows are legal
if the one is. -/
theorem rows_stays {k : Known} {x l s : EReal} (hk : k = .failedAt x ∨ k = .running x) (hs : l < s) (hx : s < x)
    (hl : k.Legal l ⊤) (P : Measure EReal) (f : EReal → ℝ) :
    ((Known.running s).Legal l ⊤ ∧ k.Legal s ⊤) ∧
      (Known.running s).value P f l ⊤ + k.value P f s ⊤ = k.value P f l ⊤ := by
  have hst : s < ⊤ := hx.trans_le le_top
  rcases hk with rfl | rfl
  · exact ⟨⟨⟨hs.le, hst⟩, hx, hl.2⟩, by simp only [Known.value]; ring⟩
  · exact ⟨⟨⟨hs.le, hst⟩, hx.le, hl.2⟩, by simp only [Known.value]; ring⟩

/-! ## Theorem 2 (c) -/

/-- What the rows add without the scale. -/
lemma ell_eq_scale (P : Measure EReal) (f : EReal → ℝ) (D : List Entry) :
    ell P f D = scale D * (D.map fun e => e.n * e.w * e.terms.value P f).sum := by
  rw [ell, ← List.sum_map_mul_left]
  exact congrArg List.sum (List.map_congr_left fun e _ => by ring)

/-- Without weights the scale is 1. -/
lemma scale_one {D : List Entry} (hw : ∀ e ∈ D, e.w = 1) (hn : units D ≠ 0) : scale D = 1 := by
  have : heavy D = units D := congrArg List.sum (List.map_congr_left fun e he => by rw [hw e he, mul_one])
  rw [scale, this, div_self hn]

/-- **Theorem 2 (b)**, in the data. The row `r` says `k`, a failure at `x` or a unit running there, with the window from `l`; `r₁` and `r₂` are its
two stays, with the same count and weight. The cut adds a row, so with weights it changes their scale: `ℓ / k` is the same, and so is the
best answer. Without weights `ℓ` is the same. -/
theorem rows_stays_data {form : Form} {r r₁ r₂ : Typed} {t t₁ t₂ : Terms} {k : Known} {x l s : EReal}
    (hx : ∀ q ∈ [r, r₁, r₂], (q.a = q.b → Finite q.a) ∧ (form = .one → q.a = q.b))
    (ht : take form r = some t) (ht₁ : take form r₁ = some t₁) (ht₂ : take form r₂ = some t₂)
    (hr : told form r = some k ∧ r.tl = l ∧ r.tr = ⊤) (hr₁ : told form r₁ = some (.running s) ∧ r₁.tl = l ∧ r₁.tr = ⊤)
    (hr₂ : told form r₂ = some k ∧ r₂.tl = s ∧ r₂.tr = ⊤) (hk : k = .failedAt x ∨ k = .running x) (hs : l < s) (hsx : s < x)
    {n w : ℝ} (A B : List Entry) (hd : scale (A ++ ⟨t, n, w⟩ :: B) ≠ 0) (hd' : scale (A ++ ⟨t₁, n, w⟩ :: ⟨t₂, n, w⟩ :: B) ≠ 0) :
    (∀ P f, Life P → ell P f (A ++ ⟨t₁, n, w⟩ :: ⟨t₂, n, w⟩ :: B) / scale (A ++ ⟨t₁, n, w⟩ :: ⟨t₂, n, w⟩ :: B)
      = ell P f (A ++ ⟨t, n, w⟩ :: B) / scale (A ++ ⟨t, n, w⟩ :: B)) ∧
    ((∀ e ∈ A ++ ⟨t, n, w⟩ :: B, e.w = 1) → ∀ P f, Life P →
      ell P f (A ++ ⟨t₁, n, w⟩ :: ⟨t₂, n, w⟩ :: B) = ell P f (A ++ ⟨t, n, w⟩ :: B)) := by
  have key : ∀ P f, Life P → ell P f (A ++ ⟨t₁, n, w⟩ :: ⟨t₂, n, w⟩ :: B) / scale (A ++ ⟨t₁, n, w⟩ :: ⟨t₂, n, w⟩ :: B)
      = ell P f (A ++ ⟨t, n, w⟩ :: B) / scale (A ++ ⟨t, n, w⟩ :: B) := fun P f hP => by
    obtain ⟨h0, h0'⟩ := hx r (by simp)
    obtain ⟨h1, h1'⟩ := hx r₁ (by simp)
    obtain ⟨h2, h2'⟩ := hx r₂ (by simp)
    obtain ⟨k0, a0, b0, c0⟩ := row_value h0 h0' ht hP f
    obtain ⟨k1, a1, -, c1⟩ := row_value h1 h1' ht₁ hP f
    obtain ⟨k2, a2, -, c2⟩ := row_value h2 h2' ht₂ hP f
    obtain rfl : k = k0 := Option.some.inj (hr.1.symm.trans a0)
    obtain rfl : Known.running s = k1 := Option.some.inj (hr₁.1.symm.trans a1)
    obtain rfl : k = k2 := Option.some.inj (hr₂.1.symm.trans a2)
    rw [hr.2.1, hr.2.2] at b0 c0
    rw [hr₁.2.1, hr₁.2.2] at c1
    rw [hr₂.2.1, hr₂.2.2] at c2
    have e := (rows_stays hk hs hsx b0 P f).2
    rw [← c0, ← c1, ← c2] at e
    rw [ell_eq_scale, ell_eq_scale, mul_div_cancel_left₀ _ hd, mul_div_cancel_left₀ _ hd']
    simp only [List.map_append, List.map_cons, List.sum_append, List.sum_cons, ← e]
    ring
  refine ⟨key, fun hw P f hP => ?_⟩
  have h1 : scale (A ++ ⟨t, n, w⟩ :: B) = 1 := scale_one hw fun h => hd (by rw [scale, h, zero_div])
  have h2 : scale (A ++ ⟨t₁, n, w⟩ :: ⟨t₂, n, w⟩ :: B) = 1 := by
    refine scale_one (fun e he => ?_) fun h => hd' (by rw [scale, h, zero_div])
    have hw' : w = 1 := hw ⟨t, n, w⟩ (by simp)
    simp only [List.mem_append, List.mem_cons] at he
    rcases he with he | rfl | rfl | he
    · exact hw e (by simp [he])
    · exact hw'
    · exact hw'
    · exact hw e (by simp [he])
  have := key P f hP
  rwa [h1, h2, div_one, div_one] at this

/-- **Theorem 2 (c)**. Without weights the log-likelihood of joined data is the sum of the two. -/
theorem rows_joined {D D' : List Entry} (hw : ∀ e ∈ D ++ D', e.w = 1) (hn : units D ≠ 0) (hn' : units D' ≠ 0)
    (h : units (D ++ D') ≠ 0) (P : Measure EReal) (f : EReal → ℝ) : ell P f (D ++ D') = ell P f D + ell P f D' := by
  rw [ell_eq_scale, ell_eq_scale, ell_eq_scale, scale_one hw h, scale_one (fun e he => hw e (List.mem_append_left _ he)) hn,
    scale_one (fun e he => hw e (List.mem_append_right _ he)) hn']
  simp [List.sum_append]

/-- **Theorem 2 (c)**. With weights `ℓ / k` is what adds up. -/
theorem rows_joined_weights {D D' : List Entry} (hk : scale D ≠ 0) (hk' : scale D' ≠ 0) (h : scale (D ++ D') ≠ 0)
    (P : Measure EReal) (f : EReal → ℝ) :
    ell P f (D ++ D') / scale (D ++ D') = ell P f D / scale D + ell P f D' / scale D' := by
  rw [ell_eq_scale, ell_eq_scale, ell_eq_scale, mul_div_cancel_left₀ _ h, mul_div_cancel_left₀ _ hk, mul_div_cancel_left₀ _ hk']
  simp [List.sum_append]

/-! ## Theorem 2 (e) -/

/-- The units that failed at a known age, counted as the likelihood counts them. -/
noncomputable def failures (D : List Entry) : ℝ :=
  (D.map fun e => e.n * (scale D * e.w) * match e.terms.term with | .dens _ => 1 | _ => 0).sum

/-- The rows on another clock. By Lemma 1 these are the terms of the rows with the new ages. -/
def onClock (g : EReal → EReal) (D : List Entry) : List Entry := D.map fun e => ⟨e.terms.map g, e.n, e.w⟩

/-- **Theorem 2 (e)** for any clock `g` that keeps the order of the ages. `X` has the law `P` with the density `f`, and `g X` the law
`P.map g` with the density `f'`, which is `q` times `f` at the ages of the failures. -/
theorem rows_clock {g : EReal → EReal} (hg : StrictMono g) (hm : Measurable g) {P : Measure EReal}
    {f f' : EReal → ℝ} {q : ℝ} (hq : 0 < q) {D : List Entry}
    (hf : ∀ e ∈ D, ∀ x, e.terms.term = .dens x → 0 < f x ∧ f' (g x) = q * f x) :
    ell (P.map g) f' (onClock g D) = ell P f D + failures D * Real.log q := by
  have hs : scale (onClock g D) = scale D := by simp [scale, units, heavy, onClock, Function.comp_def]
  -- the chances do not change
  have c1 : ∀ a b, (P.map g).real (Ioc (g a) (g b)) = P.real (Ioc a b) := fun a b => by
    rw [measureReal_def, Measure.map_apply hm measurableSet_Ioc, measureReal_def]
    congr 2; ext x; simp [hg.lt_iff_lt, hg.le_iff_le]
  have c2 : ∀ a, (P.map g).real (Ioi (g a)) = P.real (Ioi a) := fun a => by
    rw [measureReal_def, Measure.map_apply hm measurableSet_Ioi, measureReal_def]
    congr 2; ext x; simp [hg.lt_iff_lt]
  have c3 : ∀ a, (P.map g).real (Iic (g a)) = P.real (Iic a) := fun a => by
    rw [measureReal_def, Measure.map_apply hm measurableSet_Iic, measureReal_def]
    congr 2; ext x; simp [hg.le_iff_le]
  have one : ∀ e ∈ D, (e.terms.map g).value (P.map g) f'
      = e.terms.value P f + (match e.terms.term with | .dens _ => 1 | _ => 0) * Real.log q := by
    intro e he
    obtain ⟨⟨t, win⟩, n, w⟩ := e
    have hf := hf _ he
    simp only at hf
    cases win with
    | none =>
      cases t with
      | dens x =>
        obtain ⟨p, e⟩ := hf x rfl
        simp only [Terms.value, Terms.map, Option.map_none, e, Real.log_mul hq.ne' p.ne']; ring
      | above x => simp only [Terms.value, Terms.map, Option.map_none, c2]; ring
      | below x => simp only [Terms.value, Terms.map, Option.map_none, c3]; ring
      | inside a b => simp only [Terms.value, Terms.map, Option.map_none, c1]; ring
    | some win =>
      cases t with
      | dens x =>
        obtain ⟨p, e⟩ := hf x rfl
        simp only [Terms.value, Terms.map, Option.map_some, c1, e, Real.log_mul hq.ne' p.ne']; ring
      | above x => simp only [Terms.value, Terms.map, Option.map_some, c1, c2]; ring
      | below x => simp only [Terms.value, Terms.map, Option.map_some, c1, c3]; ring
      | inside a b => simp only [Terms.value, Terms.map, Option.map_some, c1]; ring
  unfold ell
  rw [hs, onClock, List.map_map, failures, ← List.sum_map_mul_right, ← List.sum_map_add]
  refine congrArg List.sum (List.map_congr_left fun e he => ?_)
  simp only [Function.comp, one e he]; ring

/-- Dividing every age by a number above 0 is such a clock. -/
theorem divide_clock {q : ℝ} (hq : 0 < q) : StrictMono (fun x : EReal => x / (q : EReal)) ∧ Measurable (fun x : EReal => x / (q : EReal)) ∧
    (⊥ : EReal) / (q : EReal) = ⊥ ∧ (⊤ : EReal) / (q : EReal) = ⊤ := by
  have h : StrictMono (fun x : EReal => x / (q : EReal)) :=
    EReal.strictMono_div_right_of_pos (EReal.coe_pos.mpr hq) (EReal.coe_ne_top q)
  exact ⟨h, h.monotone.measurable, EReal.bot_div_of_pos_ne_top (EReal.coe_pos.mpr hq) (EReal.coe_ne_top q),
    EReal.top_div_of_pos_ne_top (EReal.coe_pos.mpr hq) (EReal.coe_ne_top q)⟩

/-- **Theorem 2 (e)** of rows.rst, `rescale_time(q)`, for a family of laws `P θ` with the densities `f θ`, where `new θ` is the law
of `X / q`: the log-likelihoods differ by a number that is the same for every law. -/
theorem rows_rescaled {Θ : Type*} {P : Θ → Measure EReal} {f : Θ → EReal → ℝ} {new : Θ → Θ} {q : ℝ} (hq : 0 < q)
    (hP : ∀ θ, P (new θ) = (P θ).map fun x => x / (q : EReal)) {D : List Entry}
    (hf : ∀ θ, ∀ e ∈ D, ∀ x, e.terms.term = .dens x → 0 < f θ x ∧ f (new θ) (x / (q : EReal)) = q * f θ x) (θ : Θ) :
    ell (P (new θ)) (f (new θ)) (onClock (fun x => x / (q : EReal)) D) = ell (P θ) (f θ) D + failures D * Real.log q := by
  obtain ⟨h1, h2, -, -⟩ := divide_clock hq
  rw [hP]
  exact rows_clock h1 h2 hq (hf θ)

/-- So the best answer of the new data is that of the old on the new clock, and each region of the likelihood ratio too: a law is as
far below another one as before. -/
theorem rows_rescaled_regions {Θ : Type*} {P : Θ → Measure EReal} {f : Θ → EReal → ℝ} {new : Θ → Θ} {q : ℝ} (hq : 0 < q)
    (hP : ∀ θ, P (new θ) = (P θ).map fun x => x / (q : EReal)) {D : List Entry}
    (hf : ∀ θ, ∀ e ∈ D, ∀ x, e.terms.term = .dens x → 0 < f θ x ∧ f (new θ) (x / (q : EReal)) = q * f θ x) (θ θ₀ : Θ) :
    ell (P (new θ₀)) (f (new θ₀)) (onClock (fun x => x / (q : EReal)) D) - ell (P (new θ)) (f (new θ)) (onClock (fun x => x / (q : EReal)) D)
      = ell (P θ₀) (f θ₀) D - ell (P θ) (f θ) D := by
  rw [rows_rescaled hq hP hf, rows_rescaled hq hP hf]; ring

/-! ## Theorem 6 -/

section
variable {Z : Type*}

/-- A row of a regression that was taken: its terms, its multiplier `m = n k w`, and its covariates. -/
structure ZEntry (Z : Type*) where
  terms : Terms
  m : ℝ
  z : Z

/-- One part of the split: the rows that a mask picks, in their order, and the covariates that the same mask picks (`add_covariates`),
put side by side again, the `k`-th to the `k`-th. -/
def part (mask : ZEntry Z → Bool) (D : List (ZEntry Z)) : List (ZEntry Z × Z) :=
  (D.filter mask).zip ((D.filter mask).map ZEntry.z)

def maskO (e : ZEntry Z) : Bool := match e.terms.term with | .dens _ => true | _ => false
def maskR (e : ZEntry Z) : Bool := match e.terms.term with | .above _ => true | _ => false
def maskL (e : ZEntry Z) : Bool := match e.terms.term with | .below _ => true | _ => false
def maskI (e : ZEntry Z) : Bool := match e.terms.term with | .inside _ _ => true | _ => false
def maskT (e : ZEntry Z) : Bool := e.terms.window.isSome

/-- What a term, or a window, is worth under the law of the covariates `z`. -/
noncomputable def termAt (P : Z → Measure EReal) (f : Z → EReal → ℝ) (e : ZEntry Z) (z : Z) : ℝ :=
  Terms.value (P z) (f z) ⟨e.terms.term, none⟩
noncomputable def windowAt (P : Z → Measure EReal) (e : ZEntry Z) (z : Z) : ℝ :=
  match e.terms.window with
  | none => 0
  | some (l, r) => Real.log ((P z).real (Ioc l r))

/-- The likelihood of a regression as it is added up: over the four parts and the windows. -/
noncomputable def ellZ (P : Z → Measure EReal) (f : Z → EReal → ℝ) (D : List (ZEntry Z)) : ℝ :=
  ((part maskO D).map fun q => q.1.m * termAt P f q.1 q.2).sum + ((part maskR D).map fun q => q.1.m * termAt P f q.1 q.2).sum
  + ((part maskL D).map fun q => q.1.m * termAt P f q.1 q.2).sum + ((part maskI D).map fun q => q.1.m * termAt P f q.1 q.2).sum
  - ((part maskT D).map fun q => q.1.m * windowAt P q.1 q.2).sum

lemma part_sum (mask : ZEntry Z → Bool) (D : List (ZEntry Z)) (g : ZEntry Z → Z → ℝ) :
    ((part mask D).map fun q => g q.1 q.2).sum = (D.map fun e => if mask e then g e e.z else 0).sum := by
  induction D with
  | nil => rfl
  | cons e D ih =>
    unfold part at ih ⊢
    by_cases h : mask e = true
    · simp only [List.filter_cons, h, ite_true, List.map_cons, List.zip_cons_cons, List.sum_cons, ih]
    · simp only [List.filter_cons, h, List.map_cons, List.sum_cons]; simpa using ih

/-- **Theorem 6** of rows.rst. The parts and their covariates are cut with the same masks, so what is added up is the sum over the rows,
each under the law of its own covariates. -/
theorem rows_regression (P : Z → Measure EReal) (f : Z → EReal → ℝ) (D : List (ZEntry Z)) :
    ellZ P f D = (D.map fun e => e.m * e.terms.value (P e.z) (f e.z)).sum := by
  unfold ellZ
  rw [part_sum maskO D fun e z => e.m * termAt P f e z, part_sum maskR D fun e z => e.m * termAt P f e z,
    part_sum maskL D fun e z => e.m * termAt P f e z, part_sum maskI D fun e z => e.m * termAt P f e z,
    part_sum maskT D fun e z => e.m * windowAt P e z]
  induction D with
  | nil => simp
  | cons e D ih =>
    simp only [List.map_cons, List.sum_cons, ← ih]
    obtain ⟨⟨t, win⟩, m, z⟩ := e
    cases t <;> cases win <;>
      simp [maskO, maskR, maskL, maskI, maskT, termAt, windowAt, Terms.value] <;> ring
end

end Surpyval.RowsChanges

#print axioms Surpyval.RowsChanges.rows_taken
#print axioms Surpyval.RowsChanges.rows_same_units
#print axioms Surpyval.RowsChanges.rows_any_order
#print axioms Surpyval.RowsChanges.rows_put_together
#print axioms Surpyval.RowsChanges.rows_taken_apart
#print axioms Surpyval.RowsChanges.rows_stays
#print axioms Surpyval.RowsChanges.rows_stays_data
#print axioms Surpyval.RowsChanges.rows_joined
#print axioms Surpyval.RowsChanges.rows_joined_weights
#print axioms Surpyval.RowsChanges.rows_clock
#print axioms Surpyval.RowsChanges.rows_rescaled
#print axioms Surpyval.RowsChanges.rows_rescaled_regions
#print axioms Surpyval.RowsChanges.rows_regression
