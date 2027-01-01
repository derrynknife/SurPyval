import SurpyvalProofs.WindowedLaw

/-!
# Rows seen through windows, their log-likelihood, and the laws that a member can tend to

The page "Proofs for Fits to Truncated Data" (`docs/proofs/truncated.rst`), its parts "The families and the data" and "The limits". A row (`LineRow`) says
that its units failed in the range from `a` to `b`, or at the time `y`, and that they are in the data because they failed in the window from `l` to `r`. Each
end can be infinite. Time is the log of the age for a Weibull, a LogNormal and a LogLogistic, and the age itself for the others.

* `ell L rows p` is the log-likelihood of the page at the member `p = (μ / σ, 1 / σ)`.
* `latestStart` is `s*`, `earliestEnd` is `e*`, and a time between them explains every row (`Explained`).
* `LimitLaw` lists the laws that a member can tend to inside the windows: every failure at one time (`T` of the page), the flat law (`A`), a density that falls
  exponentially (`X₊(H)`) and one that rises (`X₋(H)`); `Allowed` says which of them the rows do not rule out, and `value` what the log-likelihood tends to.
* `best rows` is `B`: the least upper bound of these values, and `⊥` where all are ruled out.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.WindowedRows

open FirstPageLaw FirstPageRows FirstPageExists WindowedLaw

/-! ## The log-likelihood -/

/-- What a row adds to the log-likelihood `ℓ` of the page. -/
noncomputable def value (L : Law) (p : ℝ × ℝ) (row : LineRow) : ℝ :=
  row.n * ((match row.seen with
    | .at y => log (de L p y)
    | .within a b => log (ch L p a b)) - log (ch L p row.l row.r))

/-- The log-likelihood `ℓ(a, b)` of the page, at `p = (μ / σ, 1 / σ) = (-b, a)`. -/
noncomputable def ell (L : Law) (rows : List LineRow) (p : ℝ × ℝ) : ℝ := (rows.map (value L p)).sum

/-- The rows of the page: a weight above 0, the range in its window, and a range that is not the whole window (such a row says nothing and is left out). A
failure at a known time comes after the start of its window. -/
def Good (row : LineRow) : Prop := row.Legal ∧ row.Says

/-- The same for a row or its mirror image: a failure at a known time may be at either end of its window. -/
def Wide (row : LineRow) : Prop :=
  0 < row.n ∧ row.l < row.r ∧ match row.seen with
    | .at y => row.l ≤ y ∧ (y : EReal) ≤ row.r
    | .within a b => row.l ≤ a ∧ a < b ∧ b ≤ row.r ∧ (row.l < a ∨ b < row.r)

/-- A failure at a known time. -/
def Exact (row : LineRow) : Prop := ∃ y, row.seen = .at y

/-- The start `p` of the range; the time itself of a failure at a known time. -/
def startOf (row : LineRow) : EReal :=
  match row.seen with
  | .at y => y
  | .within a _ => a

/-- The end `q` of the range. -/
def endOf (row : LineRow) : EReal :=
  match row.seen with
  | .at y => y
  | .within _ b => b

open Classical in
/-- The start of a range that starts inside its window, `⊥` for another. -/
noncomputable def startsAt (row : LineRow) : EReal := if row.l < startOf row then startOf row else ⊥

open Classical in
/-- The end of a range that ends inside its window, `⊤` for another. -/
noncomputable def endsAt (row : LineRow) : EReal := if endOf row < row.r then endOf row else ⊤

/-- `s*` of the page: the latest start of the ranges that start inside their windows, `⊥` if there are none. -/
noncomputable def latestStart (rows : List LineRow) : EReal := ⨆ row ∈ rows, startsAt row

/-- `e*` of the page: the earliest end of the ranges that end inside their windows, `⊤` if there are none. -/
noncomputable def earliestEnd (rows : List LineRow) : EReal := ⨅ row ∈ rows, endsAt row

lemma latestStart_cons (row : LineRow) (rows : List LineRow) : latestStart (row :: rows) = max (startsAt row) (latestStart rows) := by
  simp [latestStart, iSup_or, iSup_sup_eq]

lemma earliestEnd_cons (row : LineRow) (rows : List LineRow) : earliestEnd (row :: rows) = min (endsAt row) (earliestEnd rows) := by
  simp [earliestEnd, iInf_or, iInf_inf_eq]

/-- The latest start is that of some row, if any row starts inside its window. -/
lemma latestStart_mem (rows : List LineRow) : latestStart rows = ⊥ ∨ ∃ row ∈ rows, startsAt row = latestStart rows := by
  induction rows with
  | nil => left; simp [latestStart]
  | cons row rows ih =>
    rw [latestStart_cons]
    rcases max_choice (startsAt row) (latestStart rows) with h | h
    · right; exact ⟨row, List.mem_cons_self, h.symm⟩
    · rw [h]; exact ih.imp id fun ⟨r, hr, e⟩ => ⟨r, List.mem_cons_of_mem _ hr, e⟩

lemma earliestEnd_mem (rows : List LineRow) : earliestEnd rows = ⊤ ∨ ∃ row ∈ rows, endsAt row = earliestEnd rows := by
  induction rows with
  | nil => left; simp [earliestEnd]
  | cons row rows ih =>
    rw [earliestEnd_cons]
    rcases min_choice (endsAt row) (earliestEnd rows) with h | h
    · right; exact ⟨row, List.mem_cons_self, h.symm⟩
    · rw [h]; exact ih.imp id fun ⟨r, hr, e⟩ => ⟨r, List.mem_cons_of_mem _ hr, e⟩

/-- The time `t` explains a row: with every failure at `t`, those that the window lets through are in the range. -/
def Explained (t : ℝ) (row : LineRow) : Prop := (row.l < startOf row → startOf row ≤ t) ∧ (endOf row < row.r → (t : EReal) ≤ endOf row)

lemma explained_iff (t : ℝ) (row : LineRow) : Explained t row ↔ startsAt row ≤ t ∧ (t : EReal) ≤ endsAt row := by
  unfold Explained startsAt endsAt; constructor
  · rintro ⟨h1, h2⟩; constructor
    · split_ifs with h; exacts [h1 h, bot_le]
    · split_ifs with h; exacts [h2 h, le_top]
  · rintro ⟨h1, h2⟩; constructor
    · intro h; rwa [ite_eq_left h] at h1
    · intro h; rwa [ite_eq_left h] at h2

lemma startsAt_eq_coe {row : LineRow} {m : ℝ} : startsAt row = m ↔ row.l < startOf row ∧ startOf row = m := by
  unfold startsAt; split_ifs with h
  · simp [h]
  · simp [h]

lemma endsAt_eq_coe {row : LineRow} {m : ℝ} : endsAt row = m ↔ endOf row < row.r ∧ endOf row = m := by
  unfold endsAt; split_ifs with h
  · simp [h]
  · simp [h]

/-- `t` explains every row exactly if `s* ≤ t ≤ e*`. -/
lemma explained_all_iff (t : ℝ) (rows : List LineRow) :
    (∀ row ∈ rows, Explained t row) ↔ latestStart rows ≤ t ∧ (t : EReal) ≤ earliestEnd rows := by
  simp only [explained_iff, latestStart, earliestEnd, iSup₂_le_iff, le_iInf₂_iff]
  exact ⟨fun h => ⟨fun row hr => (h row hr).1, fun row hr => (h row hr).2⟩, fun h row hr => ⟨h.1 row hr, h.2 row hr⟩⟩

lemma Good.wide {row : LineRow} (h : Good row) : Wide row := by
  obtain ⟨⟨hn, h⟩, hs⟩ := h
  obtain ⟨seen, l, r, n⟩ := row
  refine ⟨hn, ?_⟩
  cases seen with
  | «at» y => exact ⟨h.1.trans_le h.2, h.1.le, h.2⟩
  | within a b => exact ⟨(h.1.trans_lt h.2.1).trans_le h.2.2, h.1, h.2.1, h.2.2, hs⟩

/-! ## The laws that a member can tend to -/

/-- The best log-likelihood of `u` units on one side and `v` on the other: each side has its share. -/
noncomputable def shares (u v : ℝ) : ℝ := u * log (u / (u + v)) + v * log (v / (u + v))

open Classical in
/-- The weight of the rows of a kind. -/
noncomputable def weight (P : LineRow → Prop) (rows : List LineRow) : ℝ := (rows.map fun row => if P row then row.n else 0).sum

/-- The integral of `e^(-H y)` over the stretch from `a` to `b`. -/
noncomputable def power (H : ℝ) (a b : EReal) : ℝ := ∫ y in {y : ℝ | a < y ∧ (y : EReal) < b}, exp (-(H * y))

/-- What a row adds under the density `e^(-H y)` inside its window. -/
noncomputable def powerTerm (H : ℝ) (row : LineRow) : ℝ :=
  row.n * log ((match row.seen with
    | .at y => exp (-(H * y))
    | .within a b => power H a b) / power H row.l row.r)

/-- What a row whose window has two finite ends adds under the flat law: the log of the share of the length, with a length of 1 for a failure at a known time. -/
noncomputable def flatTerm (row : LineRow) : ℝ :=
  row.n * log ((match row.seen with
    | .at _ => 1
    | .within a b => b.toReal - a.toReal) / (row.r.toReal - row.l.toReal))

/-- The laws of the page that a member can tend to inside the windows. -/
inductive LimitLaw where
  /-- every failure at the time `c` -/
  | oneTime (c : ℝ)
  /-- the flat law -/
  | flat
  /-- a density that falls like `e^(-H y)`, all other failures before every time in the data -/
  | falling (H : ℝ)
  /-- a density that rises like `e^(H y)`, all other failures after every time in the data -/
  | rising (H : ℝ)

/-- No row rules the law out. -/
def LimitLaw.Allowed (rows : List LineRow) : LimitLaw → Prop
  | .oneTime c => latestStart rows = c ∧ earliestEnd rows = c ∧ ∀ row ∈ rows, ¬Exact row
  | .flat => ∀ row ∈ rows, startOf row ≠ ⊥ → endOf row ≠ ⊤ → row.l ≠ ⊥ ∧ row.r ≠ ⊤
  | .falling H => 0 < H ∧ ∀ row ∈ rows, row.l = ⊥ → startOf row = ⊥
  | .rising H => 0 < H ∧ ∀ row ∈ rows, row.r = ⊤ → endOf row = ⊤

/-- A unit without a window that was found failed. -/
def FoundFree (row : LineRow) : Prop := row.l = ⊥ ∧ row.r = ⊤ ∧ startOf row = ⊥

/-- A unit without a window that was still running. -/
def RunningFree (row : LineRow) : Prop := row.l = ⊥ ∧ row.r = ⊤ ∧ endOf row = ⊤

open Classical in
/-- What the log-likelihood tends to: `T`, `A`, `X₊(H)` and `X₋(H)` of the page. -/
noncomputable def LimitLaw.value (rows : List LineRow) : LimitLaw → ℝ
  | .oneTime c => shares (weight (fun row => endsAt row = c) rows) (weight (fun row => startsAt row = c) rows)
  | .flat => (rows.map fun row => if row.l ≠ ⊥ ∧ row.r ≠ ⊤ then flatTerm row else 0).sum
      + shares (weight FoundFree rows) (weight RunningFree rows)
  | .falling H => (rows.map fun row => if row.l ≠ ⊥ then powerTerm H row else 0).sum
  | .rising H => (rows.map fun row => if row.r ≠ ⊤ then powerTerm (-H) row else 0).sum

/-- `B` of the page: the highest that the log-likelihood can end at as the parameters run off, `⊥` if every law is ruled out. -/
noncomputable def best (rows : List LineRow) : EReal := ⨆ (w : LimitLaw) (_ : w.Allowed rows), ((w.value rows : ℝ) : EReal)

lemma le_best {rows : List LineRow} {w : LimitLaw} (h : w.Allowed rows) : ((w.value rows : ℝ) : EReal) ≤ best rows :=
  le_iSup₂_of_le w h le_rfl

lemma best_eq_bot {rows : List LineRow} (h : ∀ w : LimitLaw, ¬w.Allowed rows) : best rows = ⊥ := by
  simp [best, h]

/-! ## Sums over the rows -/

lemma ell_cons (L : Law) (row : LineRow) (rows : List LineRow) (p : ℝ × ℝ) : ell L (row :: rows) p = value L p row + ell L rows p := by
  simp [ell]

lemma ell_append (L : Law) (s t : List LineRow) (p : ℝ × ℝ) : ell L (s ++ t) p = ell L s p + ell L t p := by
  simp [ell]

lemma ell_split (L : Law) {rows : List LineRow} {row : LineRow} (h : row ∈ rows) :
    ∃ rest : List LineRow, (∀ r ∈ rest, r ∈ rows) ∧ ∀ p, ell L rows p = value L p row + ell L rest p := by
  obtain ⟨s, t, rfl⟩ := List.append_of_mem h
  refine ⟨s ++ t, fun r hr => ?_, fun p => ?_⟩
  · simp only [List.mem_append, List.mem_cons] at hr ⊢; tauto
  · rw [ell_append, ell_cons, ell_append]; ring

/-- Where every row adds little beside a size that grows, so do all together. -/
lemma ell_small {L : Law} {F : Filter (ℝ × ℝ)} {S : ℝ × ℝ → ℝ} (hS : ∀ᶠ p in F, 0 ≤ S p) {rows : List LineRow}
    (h : ∀ row ∈ rows, ∀ ε : ℝ, 0 < ε → ∀ᶠ p in F, value L p row ≤ ε * S p) :
    ∀ ε : ℝ, 0 < ε → ∀ᶠ p in F, ell L rows p ≤ ε * S p := by
  induction rows with
  | nil => intro ε hε; filter_upwards [hS] with p hp; simpa [ell] using mul_nonneg hε.le hp
  | cons row rows ih =>
    intro ε hε
    filter_upwards [h row List.mem_cons_self (ε / 2) (by positivity), ih (fun r hr => h r (List.mem_cons_of_mem _ hr)) (ε / 2) (by positivity)]
      with p h1 h2
    rw [ell_cons]; linarith

/-- ... and if some row loses as much as a share of that size, the log-likelihood falls without end. -/
lemma ell_sinks {L : Law} {F : Filter (ℝ × ℝ)} {S : ℝ × ℝ → ℝ} (hS : Tendsto S F atTop) {rows : List LineRow}
    (h : ∀ row ∈ rows, ∀ ε : ℝ, 0 < ε → ∀ᶠ p in F, value L p row ≤ ε * S p)
    (hx : ∃ row ∈ rows, ∃ c : ℝ, 0 < c ∧ ∀ᶠ p in F, value L p row ≤ -(c * S p)) : Tendsto (ell L rows) F atBot := by
  obtain ⟨row, hr, c, hc, hv⟩ := hx
  obtain ⟨rest, hsub, e⟩ := ell_split L hr
  have small := ell_small (hS.eventually (eventually_ge_atTop 0)) (fun r hr => h r (hsub r hr)) (c / 2) (by positivity)
  refine tendsto_atBot_mono' F ?_ (tendsto_neg_atTop_atBot.comp (hS.const_mul_atTop (by positivity : 0 < c / 2)))
  filter_upwards [hv, small] with p h1 h2
  simp only [Function.comp]
  rw [e]; linarith

/-- The same where every row stays below some number and one falls without end. -/
lemma ell_sinks_of_bounded {L : Law} {F : Filter (ℝ × ℝ)} {rows : List LineRow}
    (h : ∀ row ∈ rows, ∃ C : ℝ, ∀ᶠ p in F, value L p row ≤ C) (hx : ∃ row ∈ rows, Tendsto (fun p => value L p row) F atBot) :
    Tendsto (ell L rows) F atBot := by
  obtain ⟨row, hr, hv⟩ := hx
  obtain ⟨rest, hsub, e⟩ := ell_split L hr
  have bound : ∃ C : ℝ, ∀ᶠ p in F, ell L rest p ≤ C := by
    have h := fun r hr => h r (hsub r hr)
    clear hsub e
    induction rest with
    | nil => exact ⟨0, Eventually.of_forall fun p => by simp [ell]⟩
    | cons r rest ih =>
      obtain ⟨C1, h1⟩ := h r List.mem_cons_self
      obtain ⟨C2, h2⟩ := ih fun r hr => h r (List.mem_cons_of_mem _ hr)
      exact ⟨C1 + C2, by filter_upwards [h1, h2] with p h1 h2; rw [ell_cons]; linarith⟩
  obtain ⟨C, hC⟩ := bound
  refine tendsto_atBot_mono' F ?_ (tendsto_atBot_add_const_right F C hv)
  filter_upwards [hC] with p h1
  rw [e]; linarith

lemma weight_cons (P : LineRow → Prop) (row : LineRow) (rows : List LineRow) : weight P (row :: rows) = weight P [row] + weight P rows := by
  simp [weight]

lemma weight_one {P : LineRow → Prop} {row : LineRow} (h : P row) : weight P [row] = row.n := by simp [weight, h]

lemma weight_none {P : LineRow → Prop} {row : LineRow} (h : ¬P row) : weight P [row] = 0 := by simp [weight, h]

lemma weight_nonneg {P : LineRow → Prop} {rows : List LineRow} (h : ∀ row ∈ rows, Wide row) : 0 ≤ weight P rows := by
  classical
  refine List.sum_nonneg fun x hx => ?_
  obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hx
  split_ifs
  · exact (h row hr).1.le
  · exact le_rfl

/-! ## One row -/

variable {L : Law}

/-- A range never adds more than 0. -/
lemma value_range_nonpos {row : LineRow} (h : Wide row) (he : ¬Exact row) {p : ℝ × ℝ} (hp : p ∈ half) : value L p row ≤ 0 := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hlr, h⟩ := h
  cases seen with
  | «at» y => exact absurd ⟨y, rfl⟩ he
  | within a b =>
    obtain ⟨h1, h2, h3, -⟩ := h
    refine mul_nonpos_of_nonneg_of_nonpos hn.le (sub_nonpos.mpr (log_le_log (ch_pos hp h2) (ch_mono hp h1 h3)))

/-- ... and always less, as it says something. -/
lemma value_range_neg {row : LineRow} (h : Wide row) (he : ¬Exact row) {p : ℝ × ℝ} (hp : p ∈ half) : value L p row < 0 := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hlr, h⟩ := h
  cases seen with
  | «at» y => exact absurd ⟨y, rfl⟩ he
  | within a b =>
    obtain ⟨h1, h2, h3, h4⟩ := h
    refine mul_neg_of_pos_of_neg hn (sub_neg.mpr (log_lt_log (ch_pos hp h2) ?_))
    have m := place_mono (a := p.1) (show 0 < p.2 from hp)
    have a1 := L.Fe_mono.monotone (m.monotone h1)
    have a2 := L.Fe_mono.monotone (m.monotone h3)
    unfold ch Law.chance
    rcases h4 with h4 | h4
    · have := L.Fe_mono (m h4); linarith
    · have := L.Fe_mono (m h4); linarith

lemma continuous_ch (a b : EReal) : Continuous fun p : ℝ × ℝ => ch L p a b := (continuous_Fe_place L b).sub (continuous_Fe_place L a)

lemma continuous_de (y : ℝ) : Continuous fun p : ℝ × ℝ => de L p y :=
  continuous_snd.mul (L.continuous_φ.comp (by fun_prop : Continuous fun p : ℝ × ℝ => p.2 * y - p.1))

lemma continuousOn_value {row : LineRow} (h : Wide row) : ContinuousOn (fun p => value L p row) half := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hlr, h⟩ := h
  refine continuousOn_const.mul (ContinuousOn.sub ?_ ((continuous_ch l r).continuousOn.log fun p hp => (ch_pos hp hlr).ne'))
  cases seen with
  | «at» y => exact (continuous_de y).continuousOn.log fun p hp => (de_pos hp y).ne'
  | within a b => exact (continuous_ch a b).continuousOn.log fun p hp => (ch_pos hp h.2.1).ne'

lemma continuousOn_ell {rows : List LineRow} (h : ∀ row ∈ rows, Wide row) : ContinuousOn (ell L rows) half := by
  induction rows with
  | nil => exact (continuousOn_const : ContinuousOn (fun _ : ℝ × ℝ => (0 : ℝ)) half).congr fun p _ => by simp [ell]
  | cons row rows ih =>
    have := (continuousOn_value (L := L) (h row List.mem_cons_self)).add (ih fun r hr => h r (List.mem_cons_of_mem _ hr))
    exact this.congr fun p _ => ell_cons L row rows p

/-! ## The mirror image -/

lemma value_flip (L : Law) (p : ℝ × ℝ) (row : LineRow) : value L.mirror (turned p) row.flip = value L p row := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen <;> simp only [value, LineRow.flip, ch_turned, de_turned]

lemma ell_flip (L : Law) (rows : List LineRow) (p : ℝ × ℝ) : ell L.mirror (rows.map LineRow.flip) (turned p) = ell L rows p := by
  simp only [ell, List.map_map]
  exact congrArg List.sum (List.map_congr_left fun row _ => value_flip L p row)

lemma startOf_flip (row : LineRow) : startOf row.flip = -endOf row := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen <;> simp [startOf, endOf, LineRow.flip]

lemma endOf_flip (row : LineRow) : endOf row.flip = -startOf row := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen <;> simp [startOf, endOf, LineRow.flip]

@[simp] lemma flip_l (row : LineRow) : row.flip.l = -row.r := rfl
@[simp] lemma flip_r (row : LineRow) : row.flip.r = -row.l := rfl
@[simp] lemma flip_n (row : LineRow) : row.flip.n = row.n := rfl

lemma startsAt_flip (row : LineRow) : startsAt row.flip = -endsAt row := by
  simp only [startsAt, endsAt, startOf_flip, flip_l, EReal.neg_lt_neg_iff]
  split_ifs <;> simp

lemma endsAt_flip (row : LineRow) : endsAt row.flip = -startsAt row := by
  simp only [startsAt, endsAt, endOf_flip, flip_r, EReal.neg_lt_neg_iff]
  split_ifs <;> simp

lemma exact_flip (row : LineRow) : Exact row.flip ↔ Exact row := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen <;> simp [Exact, LineRow.flip]

lemma wide_flip {row : LineRow} (h : Wide row) : Wide row.flip := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hlr, h⟩ := h
  refine ⟨hn, EReal.neg_lt_neg_iff.mpr hlr, ?_⟩
  cases seen with
  | «at» y => exact ⟨by simpa [LineRow.flip] using h.2, by simpa [LineRow.flip] using h.1⟩
  | within a b =>
    obtain ⟨h1, h2, h3, h4⟩ := h
    exact ⟨EReal.neg_le_neg_iff.mpr h3, EReal.neg_lt_neg_iff.mpr h2, EReal.neg_le_neg_iff.mpr h1,
      h4.symm.imp EReal.neg_lt_neg_iff.mpr EReal.neg_lt_neg_iff.mpr⟩

lemma neg_iInf_mem (rows : List LineRow) (f : LineRow → EReal) : -(⨅ row ∈ rows, f row) = ⨆ row ∈ rows, -f row := by
  refine le_antisymm ?_ ?_
  · rw [EReal.neg_le, le_iInf₂_iff]
    intro row hr
    rw [EReal.neg_le]; exact le_iSup₂_of_le row hr le_rfl
  · refine iSup₂_le fun row hr => ?_
    rw [EReal.neg_le_neg_iff]; exact iInf₂_le row hr

lemma latestStart_flip (rows : List LineRow) : latestStart (rows.map LineRow.flip) = -earliestEnd rows := by
  rw [earliestEnd, neg_iInf_mem, latestStart]
  refine le_antisymm (iSup₂_le fun row hr => ?_) (iSup₂_le fun row hr => ?_)
  · obtain ⟨r, hr', rfl⟩ := List.mem_map.mp hr
    exact le_iSup₂_of_le r hr' (startsAt_flip r).le
  · exact le_iSup₂_of_le row.flip (List.mem_map_of_mem hr) (startsAt_flip row).ge

lemma flip_all (rows : List LineRow) : (rows.map LineRow.flip).map LineRow.flip = rows := by
  rw [List.map_map]; exact (List.map_congr_left fun row _ => LineRow.flip_flip row).trans (List.map_id rows)

lemma earliestEnd_flip (rows : List LineRow) : earliestEnd (rows.map LineRow.flip) = -latestStart rows := by
  have := latestStart_flip (rows.map LineRow.flip)
  rw [flip_all] at this
  rw [this, neg_neg]

lemma weight_flip (P : LineRow → Prop) (rows : List LineRow) : weight P (rows.map LineRow.flip) = weight (fun row => P row.flip) rows := by
  simp only [weight, List.map_map]; rfl

lemma shares_comm (u v : ℝ) : shares u v = shares v u := by unfold shares; rw [add_comm u v]; ring

lemma power_flip (H : ℝ) (a b : EReal) : power H (-b) (-a) = power (-H) a b := by
  unfold power
  have e : {y : ℝ | -b < (y : EReal) ∧ (y : EReal) < -a} = (fun y => -y) ⁻¹' {y : ℝ | a < y ∧ (y : EReal) < b} := by
    ext y
    simp only [mem_ofPred_eq, mem_preimage, EReal.coe_neg]
    rw [EReal.neg_lt_comm, EReal.lt_neg_comm]; tauto
  have := (Measure.measurePreserving_neg (volume : Measure ℝ)).setIntegral_preimage_emb (Homeomorph.neg ℝ).measurableEmbedding
    (fun y => exp (-(-H * y))) {y : ℝ | a < y ∧ (y : EReal) < b}
  rw [e, ← this]
  refine integral_congr_ae (Eventually.of_forall fun y => ?_)
  simp

lemma powerTerm_flip (H : ℝ) (row : LineRow) : powerTerm H row.flip = powerTerm (-H) row := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => simp only [powerTerm, LineRow.flip, power_flip]; ring_nf
  | within a b => simp only [powerTerm, LineRow.flip, power_flip]

lemma flatTerm_flip (row : LineRow) : flatTerm row.flip = flatTerm row := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => simp only [flatTerm, LineRow.flip, EReal.toReal_neg_eq]; ring_nf
  | within a b => simp only [flatTerm, LineRow.flip, EReal.toReal_neg_eq]; ring_nf

/-- The mirror image of a limit law. -/
def LimitLaw.flip : LimitLaw → LimitLaw
  | .oneTime c => .oneTime (-c)
  | .flat => .flat
  | .falling H => .rising H
  | .rising H => .falling H

lemma allowed_flip {rows : List LineRow} {w : LimitLaw} (h : w.Allowed rows) : w.flip.Allowed (rows.map LineRow.flip) := by
  cases w with
  | oneTime c =>
    obtain ⟨h1, h2, h3⟩ := h
    refine ⟨by rw [latestStart_flip, h2]; rfl, by rw [earliestEnd_flip, h1]; rfl, fun row hr => ?_⟩
    obtain ⟨r, hr', rfl⟩ := List.mem_map.mp hr
    rw [exact_flip]; exact h3 r hr'
  | flat =>
    intro row hr h1 h2
    obtain ⟨r, hr', rfl⟩ := List.mem_map.mp hr
    rw [startOf_flip] at h1; rw [endOf_flip] at h2
    have := h r hr' (fun e => h2 (by rw [e]; rfl)) (fun e => h1 (by rw [e]; rfl))
    simpa [and_comm] using this
  | falling H =>
    refine ⟨h.1, fun row hr h1 => ?_⟩
    obtain ⟨r, hr', rfl⟩ := List.mem_map.mp hr
    rw [endOf_flip, h.2 r hr' (by simpa using h1)]; rfl
  | rising H =>
    refine ⟨h.1, fun row hr h1 => ?_⟩
    obtain ⟨r, hr', rfl⟩ := List.mem_map.mp hr
    rw [startOf_flip, h.2 r hr' (by simpa using h1)]; rfl

lemma limitValue_flip (rows : List LineRow) (w : LimitLaw) : w.flip.value (rows.map LineRow.flip) = w.value rows := by
  cases w with
  | oneTime c =>
    simp only [LimitLaw.flip, LimitLaw.value, weight_flip, startsAt_flip, endsAt_flip, EReal.coe_neg, neg_inj]
    exact shares_comm _ _
  | flat =>
    simp only [LimitLaw.flip, LimitLaw.value, weight_flip, List.map_map, FoundFree, RunningFree]
    have e1 : (fun row : LineRow => row.flip.l = ⊥ ∧ row.flip.r = ⊤ ∧ startOf row.flip = ⊥) = RunningFree := by
      funext row; simp only [flip_l, flip_r, startOf_flip, RunningFree, EReal.neg_eq_bot_iff, EReal.neg_eq_top_iff, eq_iff_iff]; tauto
    have e2 : (fun row : LineRow => row.flip.l = ⊥ ∧ row.flip.r = ⊤ ∧ endOf row.flip = ⊤) = FoundFree := by
      funext row; simp only [flip_l, flip_r, endOf_flip, FoundFree, EReal.neg_eq_bot_iff, EReal.neg_eq_top_iff, eq_iff_iff]; tauto
    rw [e1, e2, shares_comm]
    congr 2
    refine List.map_congr_left fun row _ => ?_
    simp only [Function.comp, flip_l, flip_r, flatTerm_flip, ne_eq, EReal.neg_eq_bot_iff, EReal.neg_eq_top_iff, and_comm]
  | falling H =>
    simp only [LimitLaw.flip, LimitLaw.value, List.map_map]
    refine congrArg List.sum (List.map_congr_left fun row _ => ?_)
    simp [Function.comp, powerTerm_flip]
  | rising H =>
    simp only [LimitLaw.flip, LimitLaw.value, List.map_map]
    refine congrArg List.sum (List.map_congr_left fun row _ => ?_)
    simp [Function.comp, powerTerm_flip]

lemma best_flip (rows : List LineRow) : best (rows.map LineRow.flip) = best rows := by
  have key : ∀ rows : List LineRow, best rows ≤ best (rows.map LineRow.flip) := fun rows => iSup₂_le fun w hw => by
    rw [← limitValue_flip]; exact le_best (allowed_flip hw)
  refine le_antisymm ?_ (key rows)
  have := key (rows.map LineRow.flip)
  rwa [flip_all] at this

end Surpyval.WindowedRows
