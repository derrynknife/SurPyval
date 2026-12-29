import SurpyvalProofs.MultistateVisits
import SurpyvalProofs.MultistateCauses

/-!
# Moves only into final states, seen at visits

Theorem 5 of `docs/proofs/multistate.rst`. `may a b` says that the move from `a` to `b` is allowed. Rates can be 0, so what is compared is the
likelihood.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MultistateVisits

variable {S ρ : Type*} [Fintype S] [DecidableEq S] [Fintype ρ]

/-- Rates of the moves that are allowed. -/
def Allowed (may : S → S → Prop) (q : S → S → ℝ) : Prop := Rates q ∧ ∀ a b, ¬ may a b → q a b = 0

/-- No move is allowed out of the state. -/
def Final (may : S → S → Prop) (a : S) : Prop := ∀ b, ¬ may a b

/-- What is seen between two visits, or after one. -/
inductive Gap (S : Type*) where
  /-- in `a`, and `t` later in `b` -/
  | visit (a b : S) (t : ℝ)
  /-- in `a`, and a move from there to `b` at just `t` later -/
  | timed (a b : S) (t : ℝ)

/-- Its chance, or density. -/
noncomputable def Gap.lik (g : Gap S) (q : S → S → ℝ) : ℝ := match g with
  | .visit a b t => chance q t a b
  | .timed a b t => q a b * exp (-(leave q a * t))

/-- Between two visits some time goes by, and what is seen can happen. -/
def Gap.Legal (g : Gap S) (may : S → S → Prop) : Prop := match g with
  | .visit a b t => 0 < t ∧ (a = b ∨ (a ≠ b ∧ may a b))
  | .timed a b t => 0 ≤ t ∧ a ≠ b ∧ may a b

/-- The likelihood of all gaps, with their weights. -/
noncomputable def likAll (g : ρ → Gap S) (n : ρ → ℝ) (q : S → S → ℝ) : ℝ := ∏ i, (g i).lik q ^ n i

/-- Best rates among those allowed. -/
def IsBest (may : S → S → Prop) (g : ρ → Gap S) (n : ρ → ℝ) (q : S → S → ℝ) : Prop :=
  Allowed may q ∧ ∀ q', Allowed may q' → likAll g n q' ≤ likAll g n q

lemma leave_nonneg {q : S → S → ℝ} (hq : Rates q) (a : S) : 0 ≤ leave q a :=
  Finset.sum_nonneg fun b _ => by split_ifs; exacts [le_rfl, hq a b]

lemma leave_final {may : S → S → Prop} {q : S → S → ℝ} (hq : Allowed may q) {a : S} (ha : Final may a) : leave q a = 0 :=
  Finset.sum_eq_zero fun b _ => by split_ifs; exacts [rfl, hq.2 a b (ha b)]

/-- In a final state a unit stays. -/
lemma chance_final {may : S → S → Prop} {q : S → S → ℝ} (hq : Allowed may q) {a : S} (ha : Final may a) (t : ℝ) (b : S) :
    chance q t a b = if a = b then 1 else 0 := by
  have hz : ∀ c, gen q a c = 0 := fun c => by
    unfold gen; split_ifs
    · rw [leave_final hq ha, neg_zero]
    · exact hq.2 a c (ha c)
  have h : ∀ t, HasDerivAt (fun t => chance q t a b) 0 t := fun t => by
    refine (chance_backward q t a b).congr_deriv (Finset.sum_eq_zero fun c _ => by rw [hz, zero_mul])
  rw [← chance_zero q a b]
  exact is_const_of_deriv_eq_zero (fun t => (h t).differentiableAt) (fun t => (h t).deriv) t 0

/-- From a state all of whose moves end in final states: there still, or in one of them. -/
lemma chance_star {may : S → S → Prop} {q : S → S → ℝ} (hq : Allowed may q) {a : S} (ha : ∀ b, b ≠ a → may a b → Final may b) (t : ℝ) :
    chance q t a a = exp (-(leave q a * t)) ∧
      ∀ b, b ≠ a → leave q a * chance q t a b = q a b * (1 - exp (-(leave q a * t))) := by
  set L := leave q a
  -- the backward equations have only the state itself, and the final one
  have hback : ∀ b t, ∑ c, gen q a c * chance q t c b = -L * chance q t a b + if b = a then 0 else q a b := fun b t => by
    have h1 : ∀ c, gen q a c * chance q t c b
        = (if c = a then -L * chance q t a b else 0) + if c = b then (if b = a then 0 else q a b) else 0 := fun c => by
      by_cases hca : c = a
      · subst hca
        by_cases hcb : c = b
        · subst hcb; simp [gen, L]
        · simp [gen, hcb, L]
      · have hgen : gen q a c = q a c := by simp [gen, Ne.symm hca]
        rw [hgen, ite_eq_right hca, zero_add]
        by_cases hm : may a c
        · rw [chance_final hq (ha c hca hm)]
          by_cases hcb : c = b
          · subst hcb; simp [hca]
          · simp [hcb]
        · rw [hq.2 a c hm, zero_mul]
          by_cases hcb : c = b
          · subst hcb; simp [hca, hq.2 a c hm]
          · simp [hcb]
    simp_rw [h1, Finset.sum_add_distrib]
    simp
  have he : ∀ t, HasDerivAt (fun t : ℝ => exp (L * t)) (L * exp (L * t)) t := fun t => by
    have h : HasDerivAt (fun t : ℝ => L * t) L t := by simpa using (hasDerivAt_id t).const_mul L
    exact h.exp.congr_deriv (by ring)
  have hinv : exp (-(L * t)) * exp (L * t) = 1 := by rw [← exp_add]; simp
  constructor
  · have h : ∀ t, HasDerivAt (fun t => exp (L * t) * chance q t a a) 0 t := fun t => by
      refine ((he t).mul (chance_backward q t a a)).congr_deriv ?_
      rw [hback]; simp; ring
    have h2 := is_const_of_deriv_eq_zero (fun t => (h t).differentiableAt) (fun t => (h t).deriv) t 0
    simp only [mul_zero, exp_zero, one_mul, chance_zero, ite_true] at h2
    calc chance q t a a = exp (-(L * t)) * exp (L * t) * chance q t a a := by rw [hinv, one_mul]
      _ = _ := by rw [mul_assoc, h2, mul_one]
  · intro b hb
    have h : ∀ t, HasDerivAt (fun t => exp (L * t) * (L * chance q t a b) - q a b * exp (L * t)) 0 t := fun t => by
      refine (((he t).mul ((chance_backward q t a b).const_mul L)).sub ((he t).const_mul (q a b))).congr_deriv ?_
      rw [hback, ite_eq_right hb]; ring
    have h2 := is_const_of_deriv_eq_zero (fun t => (h t).differentiableAt) (fun t => (h t).deriv) t 0
    simp only [mul_zero, exp_zero, chance_zero, ite_eq_right (Ne.symm hb)] at h2
    have h3 : L * chance q t a b = exp (-(L * t)) * (exp (L * t) * (L * chance q t a b)) := by
      rw [← mul_assoc, hinv, one_mul]
    rw [h3, show exp (L * t) * (L * chance q t a b) = q a b * exp (L * t) - q a b by linarith, mul_sub,
      mul_left_comm, hinv]
    ring

/-! ## The likelihood is a product over the states left -/

/-- The total of a row of rates out of `a`. -/
noncomputable def rowSum (a : S) (r : S → ℝ) : ℝ := ∑ c, if c = a then 0 else r c

/-- The state in which a gap starts. -/
def Gap.start (g : Gap S) : S := match g with
  | .visit a _ _ => a
  | .timed a _ _ => a

/-- The move that a gap has seen. -/
def Gap.move (g : Gap S) : Option S := match g with
  | .visit a b _ => if b = a then none else some b
  | .timed _ b _ => some b

/-- The chance of a gap from the rates out of the state in which it starts alone. -/
noncomputable def Gap.row (g : Gap S) (r : S → ℝ) : ℝ := match g with
  | .visit a b t => if b = a then exp (-(rowSum a r * t)) else r b * MultistateWindows.total t (rowSum a r)
  | .timed a b t => r b * exp (-(rowSum a r * t))

lemma lik_eq_row {may : S → S → Prop} (hmay : ∀ a b, b ≠ a → may a b → Final may b) {q : S → S → ℝ} (hq : Allowed may q)
    (g : Gap S) : g.lik q = g.row (q g.start) := by
  cases g with
  | timed a b t => rfl
  | visit a b t =>
    obtain ⟨h1, h2⟩ := chance_star hq (hmay a) t
    simp only [Gap.lik, Gap.row, Gap.start]
    split_ifs with hb
    · subst hb; exact h1
    · by_cases hL : leave q a = 0
      · -- nothing leaves the state
        have hz : ∀ c, c ≠ a → q a c = 0 := fun c hc => by
          have := (Finset.sum_eq_zero_iff_of_nonneg fun c _ => by split_ifs; exacts [le_rfl, hq.1 a c]).mp hL c (Finset.mem_univ c)
          simpa [hc] using this
        have h0 : ∀ c, gen q a c = 0 := fun c => by
          unfold gen; split_ifs with hc
          · rw [hL, neg_zero]
          · exact hz c (Ne.symm hc)
        have h : ∀ t, HasDerivAt (fun t => chance q t a b) 0 t := fun t =>
          (chance_backward q t a b).congr_deriv (Finset.sum_eq_zero fun c _ => by rw [h0, zero_mul])
        have h3 := is_const_of_deriv_eq_zero (fun t => (h t).differentiableAt) (fun t => (h t).deriv) t 0
        rw [h3, chance_zero, ite_eq_right (Ne.symm hb), hz b hb, zero_mul]
      · have h3 := h2 b hb
        change chance q t a b = q a b * MultistateWindows.total t (leave q a)
        rw [MultistateWindows.total_eq hL]
        field_simp
        linarith

/-- What the gaps that start in `a` have. -/
noncomputable def ofState (g : ρ → Gap S) (n : ρ → ℝ) (a : S) (r : S → ℝ) : ℝ := ∏ i : {i // (g i).start = a}, (g i).row r ^ n i

lemma likAll_eq {may : S → S → Prop} (hmay : ∀ a b, b ≠ a → may a b → Final may b) {q : S → S → ℝ} (hq : Allowed may q)
    (g : ρ → Gap S) (n : ρ → ℝ) : likAll g n q = ∏ a, ofState g n a (q a) := by
  have h1 : ∀ i, (g i).lik q ^ n i = ∏ a, if (g i).start = a then (g i).row (q a) ^ n i else 1 := fun i => by
    rw [Finset.prod_ite_eq, ite_eq_left (Finset.mem_univ _), lik_eq_row hmay hq]
  rw [likAll, Finset.prod_congr rfl fun i _ => h1 i, Finset.prod_comm]
  refine Finset.prod_congr rfl fun a _ => ?_
  rw [ofState, ← Fintype.prod_subtype_mul_prod_subtype (fun i => (g i).start = a) fun i =>
    if (g i).start = a then (g i).row (q a) ^ n i else 1]
  have h2 : ∏ i : {i // ¬ (g i).start = a}, (if (g i).start = a then (g i).row (q a) ^ n i else 1) = 1 :=
    Finset.prod_eq_one fun i _ => ite_eq_right i.2
  rw [h2, mul_one]
  exact Finset.prod_congr rfl fun i _ => ite_eq_left i.2

/-! ## One state -/

/-- The move from `a` to `b` was seen. -/
def SeenMove (g : ρ → Gap S) (a b : S) : Prop := ∃ i, (g i).start = a ∧ (g i).move = some b

/-- Rates of the moves seen as rates of all: the others are 0. -/
noncomputable def widen {P : S → Prop} [DecidablePred P] (h : {b // P b} → ℝ) (c : S) : ℝ := if hc : P c then h ⟨c, hc⟩ else 0

/-- The gap as a row of competing risks, the moves seen as causes. -/
noncomputable def Gap.cause (g : Gap S) (n : ℝ) (P : S → Prop) (h : ∀ b, g.move = some b → P b) :
    MultistateCauses.CauseRow {b : S // P b} := match g with
  | .visit a b t => if hb : b = a then ⟨t, .still, n⟩ else ⟨0, .leftWithin ⟨b, h b (by simp [Gap.move, hb])⟩ t, n⟩
  | .timed _ b t => ⟨t, .left ⟨b, h b rfl⟩, n⟩

lemma total_anti {w : ℝ} (hw : 0 ≤ w) {x y : ℝ} (h : x ≤ y) : MultistateWindows.total w y ≤ MultistateWindows.total w x :=
  intervalIntegral.integral_mono_on hw (Continuous.intervalIntegrable (by fun_prop) _ _)
    (Continuous.intervalIntegrable (by fun_prop) _ _) fun u hu => exp_le_exp.mpr (by nlinarith [mul_le_mul_of_nonneg_right h hu.1])

lemma rowSum_widen {P : S → Prop} [DecidablePred P] {a : S} (ha : ¬ P a) (h : {b // P b} → ℝ) :
    rowSum a (widen h) = ∑ k, h k := by
  have h1 : ∀ c, (if c = a then 0 else widen h c) = widen h c := fun c => by
    split_ifs with hc
    · subst hc; simp [widen, ha]
    · rfl
  simp_rw [rowSum, h1]
  rw [← Fintype.sum_subtype_add_sum_subtype P (widen h)]
  have h2 : ∑ c : {c // ¬ P c}, widen h c = 0 := Finset.sum_eq_zero fun c _ => by simp [widen, c.2]
  rw [h2, add_zero]
  exact Finset.sum_congr rfl fun c _ => by simp [widen, c.2]

lemma cause_chance {P : S → Prop} [DecidablePred P] (g : Gap S) (n : ℝ) (hP : ∀ b, g.move = some b → P b)
    (ha : ¬ P g.start) (h : {b // P b} → ℝ) : (g.cause n P hP).chance h = g.row (widen h) := by
  have hs := rowSum_widen ha h
  cases g with
  | timed a b t =>
    have hb : P b := hP b rfl
    simp only [Gap.start] at hs
    simp [Gap.cause, Gap.row, MultistateCauses.CauseRow.chance, hs, widen, hb]
  | visit a b t =>
    simp only [Gap.start] at hs
    by_cases hb : b = a
    · simp [Gap.cause, Gap.row, MultistateCauses.CauseRow.chance, hs, hb]
    · have hPb : P b := hP b (by simp [Gap.move, hb])
      simp [Gap.cause, Gap.row, MultistateCauses.CauseRow.chance, hs, hb, widen, hPb, MultistateWindows.total]

lemma cause_facts {may : S → S → Prop} (G : Gap S) {n : ℝ} (hn : 0 < n) (P : S → Prop) (hP : ∀ b, G.move = some b → P b)
    (hG : G.Legal may) {a : S} (ha : G.start = a) : (G.cause n P hP).Legal ∧ (G.cause n P hP).n = n ∧
      (0 < (G.cause n P hP).T ↔ (∃ t, G = .visit a a t) ∨ ∃ b t, 0 < t ∧ G = .timed a b t) := by
  subst ha
  cases G with
  | visit c d t =>
    by_cases hd : d = c
    · subst hd
      simp only [Gap.cause, dite_true]
      exact ⟨⟨hG.1.le, hn, trivial⟩, trivial, ⟨fun _ => Or.inl ⟨t, rfl⟩, fun _ => hG.1⟩⟩
    · simp only [Gap.cause, hd, dite_false]
      refine ⟨⟨le_rfl, hn, hG.1⟩, trivial, ⟨fun h => absurd h (lt_irrefl _), ?_⟩⟩
      rintro (⟨t', h⟩ | ⟨b, t', -, h⟩)
      · injection h with _ h _; exact absurd h hd
      · cases h
  | timed c d t =>
    refine ⟨⟨hG.1, hn, trivial⟩, rfl, ⟨fun h => Or.inr ⟨d, t, h, rfl⟩, ?_⟩⟩
    rintro (⟨t', h⟩ | ⟨b, t', h', h⟩)
    · cases h
    · injection h with _ _ h; rw [Gap.cause, h]; exact h'

lemma cause_cause (G : Gap S) (n : ℝ) (P : S → Prop) (hP : ∀ b, G.move = some b → P b) {b : S} (h : G.move = some b) :
    (G.cause n P hP).cause = some ⟨b, hP b h⟩ := by
  cases G with
  | visit c d t =>
    simp only [Gap.move] at h
    split_ifs at h with hd
    obtain rfl := Option.some.inj h
    simp [Gap.cause, hd, MultistateCauses.CauseRow.cause]
  | timed c d t =>
    obtain rfl := Option.some.inj h
    rfl

lemma row_nonneg {may : S → S → Prop} {G : Gap S} (hG : G.Legal may) {r : S → ℝ} (hr : ∀ b, 0 ≤ r b) : 0 ≤ G.row r := by
  cases G with
  | visit a b t =>
    simp only [Gap.row]; split_ifs
    · exact (exp_pos _).le
    · exact mul_nonneg (hr b) (MultistateWindows.total_pos hG.1 _).le
  | timed a b t => exact mul_nonneg (hr b) (exp_pos _).le

/-- The chance is above 0 exactly if the move that was seen has a rate above 0. -/
lemma row_pos_iff {may : S → S → Prop} {G : Gap S} (hG : G.Legal may) {r : S → ℝ} :
    0 < G.row r ↔ ∀ b, G.move = some b → 0 < r b := by
  cases G with
  | visit a b t =>
    simp only [Gap.row, Gap.move]; split_ifs with h
    · simp [exp_pos]
    · rw [mul_pos_iff_of_pos_right (MultistateWindows.total_pos hG.1 _)]; simp
  | timed a b t => simp only [Gap.row, Gap.move]; rw [mul_pos_iff_of_pos_right (exp_pos _)]; simp

/-- With the rates of the move seen as they are and less in all, the chance is no less. -/
lemma row_mono {may : S → S → Prop} {G : Gap S} (hG : G.Legal may) {r r' : S → ℝ} (hr : ∀ b, 0 ≤ r b)
    (h1 : ∀ b, G.move = some b → r' b = r b) (h2 : rowSum G.start r' ≤ rowSum G.start r) :
    G.row r ≤ G.row r' ∧ (rowSum G.start r' < rowSum G.start r → (∀ b, G.move = some b → 0 < r b) →
      ((∃ t, G = .visit G.start G.start t) ∨ ∃ b t, 0 < t ∧ G = .timed G.start b t) → G.row r < G.row r') := by
  cases G with
  | visit a b t =>
    have ht : 0 < t := hG.1
    simp only [Gap.start, Gap.move] at *
    simp only [Gap.row]
    split_ifs with h
    · refine ⟨exp_le_exp.mpr (by nlinarith), fun h3 _ _ => exp_lt_exp.mpr (by nlinarith)⟩
    · rw [ite_eq_right h] at h1
      rw [h1 b rfl]
      refine ⟨mul_le_mul_of_nonneg_left (total_anti ht.le h2) (hr b), ?_⟩
      rintro - - (⟨t', h'⟩ | ⟨b', t', -, h'⟩)
      · injection h' with _ h' _; exact absurd h' h
      · cases h'
  | timed a b t =>
    have ht : 0 ≤ t := hG.1
    simp only [Gap.start] at *
    simp only [Gap.row]
    rw [h1 b rfl]
    refine ⟨mul_le_mul_of_nonneg_left (exp_le_exp.mpr (by nlinarith)) (hr b), fun h3 h4 h5 => ?_⟩
    have ht' : 0 < t := by
      rcases h5 with ⟨t', h'⟩ | ⟨b', t', h', h''⟩
      · cases h'
      · injection h'' with _ _ h''; rw [h'']; exact h'
    exact mul_lt_mul_of_pos_left (exp_lt_exp.mpr (by nlinarith)) (h4 b rfl)

/-- What is needed of the data to prove the theorem, gathered. -/
lemma seen_allowed {may : S → S → Prop} {g : ρ → Gap S} (hg : ∀ i, (g i).Legal may) {a b : S} (h : SeenMove g a b) :
    b ≠ a ∧ may a b := by
  obtain ⟨i, h1, h2⟩ := h
  have h3 := hg i
  revert h1 h2 h3
  cases g i with
  | visit c d t =>
    simp only [Gap.start, Gap.move, Gap.Legal]
    rintro rfl h2 ⟨-, h3⟩
    split_ifs at h2 with hd
    obtain rfl := Option.some.inj h2
    exact ⟨hd, (h3.resolve_left (Ne.symm hd)).2⟩
  | timed c d t =>
    simp only [Gap.start, Gap.move, Gap.Legal]
    rintro rfl h2 ⟨-, h3, h4⟩
    obtain rfl := Option.some.inj h2
    exact ⟨Ne.symm h3, h4⟩

/-- Some unit was seen to stay in `a` from one visit to the next, or left it at a known time after a visit. -/
def SeenToStay (g : ρ → Gap S) (a : S) : Prop := ∃ i, (∃ t, g i = .visit a a t) ∨ ∃ b t, 0 < t ∧ g i = .timed a b t

lemma ofState_nonneg {may : S → S → Prop} {g : ρ → Gap S} (hg : ∀ i, (g i).Legal may) {n : ρ → ℝ} {a : S} {r : S → ℝ}
    (hr : ∀ b, 0 ≤ r b) : 0 ≤ ofState g n a r := Finset.prod_nonneg fun i _ => rpow_nonneg (row_nonneg (hg i) hr) _

lemma ofState_pos_iff {may : S → S → Prop} {g : ρ → Gap S} (hg : ∀ i, (g i).Legal may) {n : ρ → ℝ} (hn : ∀ i, 0 < n i) {a : S}
    {r : S → ℝ} (hr : ∀ b, 0 ≤ r b) : 0 < ofState g n a r ↔ ∀ b, SeenMove g a b → 0 < r b := by
  constructor
  · rintro h b ⟨i, h1, h2⟩
    have h3 : 0 < (g i).row r := lt_of_le_of_ne (row_nonneg (hg i) hr) fun h0 =>
      h.ne' (Finset.prod_eq_zero (Finset.mem_univ (⟨i, h1⟩ : {i // (g i).start = a})) (by rw [← h0, zero_rpow (hn i).ne']))
    exact (row_pos_iff (hg i)).mp h3 b h2
  · exact fun h => Finset.prod_pos fun i _ => rpow_pos_of_pos ((row_pos_iff (hg i)).mpr fun b hb => h b ⟨i, i.2, hb⟩) _

/-- Of a state that was seen to be left: what was seen of it is competing risks, with the rates of the other moves at 0. -/
lemma state_causes {may : S → S → Prop} {g : ρ → Gap S} (hg : ∀ i, (g i).Legal may) {n : ρ → ℝ} (hn : ∀ i, 0 < n i) (a : S)
    [DecidablePred (SeenMove g a)] (hne : ∃ b, SeenMove g a b) :
    (∀ r : S → ℝ, (∀ b, 0 ≤ r b) → ofState g n a r ≤ ofState g n a (widen fun k : {b // SeenMove g a b} => r k)) ∧
    ((∃ h : {b // SeenMove g a b} → ℝ, (∀ k, 0 < h k) ∧ ∀ h' : {b // SeenMove g a b} → ℝ, (∀ k, 0 < h' k) →
      ofState g n a (widen h') ≤ ofState g n a (widen h)) ↔ SeenToStay g a) := by
  classical
  have hnot : ¬ SeenMove g a a := fun h => (seen_allowed hg h).1 rfl
  have : Nonempty {b // SeenMove g a b} := hne.elim fun b hb => ⟨⟨b, hb⟩⟩
  set row : {i // (g i).start = a} → MultistateCauses.CauseRow {b // SeenMove g a b} := fun i =>
    (g i).cause (n i) (SeenMove g a) fun b hb => ⟨i, i.2, hb⟩
  have hf := fun i : {i // (g i).start = a} => cause_facts (g i) (hn i) (SeenMove g a) (fun b hb => ⟨i, i.2, hb⟩) (hg i) i.2
  have hD : ∀ k, ∃ i, (row i).cause = some k := fun ⟨b, i, h1, h2⟩ => ⟨⟨i, h1⟩, cause_cause (g i) (n i) _ _ h2⟩
  have hwn : ∀ h : {b // SeenMove g a b} → ℝ, (∀ k, 0 < h k) → ∀ b, 0 ≤ widen h b := fun h hh b => by
    unfold widen; split_ifs; exacts [(hh _).le, le_rfl]
  have hlik : ∀ h : {b // SeenMove g a b} → ℝ, (∀ k, 0 < h k) → ofState g n a (widen h) = exp (MultistateCauses.logLik row h) :=
    fun h hh => by
      rw [MultistateCauses.logLik, exp_sum, ofState]
      refine Finset.prod_congr rfl fun i _ => ?_
      have hc : (row i).chance h = (g i).row (widen h) := cause_chance (g i) (n i) _ (by rw [i.2]; exact hnot) h
      have hp : 0 < (g i).row (widen h) := (row_pos_iff (hg i)).mpr fun b hb => by
        have hs : SeenMove g a b := ⟨i, i.2, hb⟩
        simp only [widen, hs, dite_true]; exact hh _
      rw [hc, (hf i).2.1, rpow_def_of_pos hp, mul_comm]
  constructor
  · intro r hr
    refine Finset.prod_le_prod₀ (fun i _ => rpow_nonneg (row_nonneg (hg i) hr) _) fun i _ =>
      rpow_le_rpow (row_nonneg (hg i) hr) ?_ (hn i).le
    refine (row_mono (hg i) hr (fun b hb => ?_) ?_).1
    · have hs : SeenMove g a b := ⟨i, i.2, hb⟩
      simp [widen, hs]
    · rw [i.2]
      refine Finset.sum_le_sum fun c _ => ?_
      split_ifs
      · exact le_rfl
      · unfold widen; split_ifs; exacts [le_rfl, hr c]
  · have h1 := MultistateCauses.causes_constant_best_iff (row := row) (fun i => (hf i).1) hD
    have h2 : (∃ h, MultistateCauses.IsBest row h) ↔ ∃ h : {b // SeenMove g a b} → ℝ, (∀ k, 0 < h k) ∧
        ∀ h' : {b // SeenMove g a b} → ℝ, (∀ k, 0 < h' k) → ofState g n a (widen h') ≤ ofState g n a (widen h) :=
      exists_congr fun h => and_congr_right fun hh => forall₂_congr fun h' hh' => by rw [hlik h hh, hlik h' hh', exp_le_exp]
    rw [← h2, h1]
    have h3 : ∀ i ∈ Finset.univ, 0 ≤ (row i).n * (row i).T := fun i _ => mul_nonneg (hf i).1.2.1.le (hf i).1.1
    constructor
    · intro hS
      obtain ⟨i, -, hi⟩ := Finset.exists_ne_zero_of_sum_ne_zero hS.ne'
      have hT : 0 < (row i).T := lt_of_le_of_ne (hf i).1.1 fun h => hi (by rw [← h, mul_zero])
      exact ⟨i, (hf i).2.2.mp hT⟩
    · rintro ⟨i, hi⟩
      have hs : (g i).start = a := by
        rcases hi with ⟨t, h⟩ | ⟨b, t, -, h⟩ <;> rw [h] <;> rfl
      exact Finset.sum_pos' h3 ⟨⟨i, hs⟩, Finset.mem_univ _, mul_pos (hf ⟨i, hs⟩).1.2.1 ((hf ⟨i, hs⟩).2.2.mpr hi)⟩

/-- **Theorem 5** of multistate.rst. The rates are the same for every unit at every time, and every move that is allowed ends in a final state. There
are best rates exactly if, for every state that a unit was seen to leave, some unit was seen to stay in it from one visit to the next, or left it at a
known time after a visit. -/
theorem visits_final_best_iff {may : S → S → Prop} (hmay : ∀ a b, b ≠ a → may a b → Final may b) {g : ρ → Gap S} {n : ρ → ℝ}
    (hg : ∀ i, (g i).Legal may) (hn : ∀ i, 0 < n i) :
    (∃ q, IsBest may g n q) ↔ ∀ a, (∃ b, SeenMove g a b) → SeenToStay g a := by
  classical
  have hsc := fun a hne => state_causes hg hn a hne
  constructor
  · rintro ⟨q, hq, hb⟩ a hne
    rw [← (hsc a hne).2]
    -- the likelihood at the best rates is above 0
    have hone : Allowed may fun a b => if may a b then 1 else 0 :=
      ⟨fun a b => by dsimp only; split_ifs <;> norm_num, fun a b h => ite_eq_right h⟩
    have hpos : 0 < likAll g n q := by
      refine lt_of_lt_of_le ?_ (hb _ hone)
      rw [likAll_eq hmay hone]
      exact Finset.prod_pos fun a _ => (ofState_pos_iff hg hn (hone.1 a)).mpr fun b h => by
        simp [(seen_allowed hg h).2]
    rw [likAll_eq hmay hq] at hpos
    have hfac : ∀ c, 0 < ofState g n c (q c) := fun c => lt_of_le_of_ne (ofState_nonneg hg (hq.1 c)) fun h0 =>
      hpos.ne' (Finset.prod_eq_zero (Finset.mem_univ c) h0.symm)
    refine ⟨fun k => q a k, fun k => (ofState_pos_iff hg hn (hq.1 a)).mp (hfac a) k k.2, fun h' hh' => ?_⟩
    -- the rates out of this state changed
    have hq' : Allowed may (Function.update q a (widen h')) := by
      constructor
      · intro c b
        by_cases hc : c = a
        · subst hc; rw [Function.update_self]; unfold widen; split_ifs; exacts [(hh' _).le, le_rfl]
        · rw [Function.update_of_ne hc]; exact hq.1 c b
      · intro c b hcb
        by_cases hc : c = a
        · subst hc; rw [Function.update_self]
          have : ¬ SeenMove g c b := fun h => hcb (seen_allowed hg h).2
          simp [widen, this]
        · rw [Function.update_of_ne hc]; exact hq.2 c b hcb
    have h1 := hb _ hq'
    rw [likAll_eq hmay hq, likAll_eq hmay hq', ← Finset.mul_prod_erase _ _ (Finset.mem_univ a),
      ← Finset.mul_prod_erase _ (fun c => ofState g n c (q c)) (Finset.mem_univ a), Function.update_self] at h1
    have h2 : ∏ c ∈ Finset.univ.erase a, ofState g n c (Function.update q a (widen h') c)
        = ∏ c ∈ Finset.univ.erase a, ofState g n c (q c) :=
      Finset.prod_congr rfl fun c hc => by rw [Function.update_of_ne (Finset.ne_of_mem_erase hc)]
    rw [h2] at h1
    exact (le_of_mul_le_mul_right h1 (Finset.prod_pos fun c _ => hfac c)).trans ((hsc a hne).1 (q a) (hq.1 a))
  · intro hall
    have hex : ∀ a, ∃ r : S → ℝ, (∀ b, 0 ≤ r b) ∧ (∀ b, ¬ may a b → r b = 0) ∧
        ∀ r' : S → ℝ, (∀ b, 0 ≤ r' b) → ofState g n a r' ≤ ofState g n a r := fun a => by
      by_cases hne : ∃ b, SeenMove g a b
      · obtain ⟨h, hh, hbest⟩ := (hsc a hne).2.mpr (hall a hne)
        have hw : ∀ b, 0 ≤ widen h b := fun b => by unfold widen; split_ifs; exacts [(hh _).le, le_rfl]
        refine ⟨widen h, hw, fun b hb => ?_, fun r' hr' => ?_⟩
        · have : ¬ SeenMove g a b := fun h => hb (seen_allowed hg h).2
          simp [widen, this]
        · by_cases hp : ∀ b, SeenMove g a b → 0 < r' b
          · exact ((hsc a hne).1 r' hr').trans (hbest _ fun k => hp k k.2)
          · rw [← ofState_pos_iff hg hn hr', not_lt] at hp
            exact hp.trans (ofState_nonneg hg hw)
      · refine ⟨fun _ => 0, fun _ => le_rfl, fun _ _ => rfl, fun r' hr' => ?_⟩
        refine Finset.prod_le_prod₀ (fun i _ => rpow_nonneg (row_nonneg (hg i) hr') _) fun i _ =>
          rpow_le_rpow (row_nonneg (hg i) hr') ?_ (hn i).le
        refine (row_mono (hg i) hr' (fun b hb => absurd ⟨b, i, i.2, hb⟩ hne) ?_).1
        refine Finset.sum_le_sum fun c _ => ?_
        split_ifs; exacts [le_rfl, hr' c]
    choose q h1 h2 h3 using hex
    refine ⟨q, ⟨h1, h2⟩, fun q' hq' => ?_⟩
    rw [likAll_eq hmay hq', likAll_eq hmay ⟨h1, h2⟩]
    exact Finset.prod_le_prod₀ (fun a _ => ofState_nonneg hg (hq'.1 a)) fun a _ => h3 a _ (hq'.1 a)

/-- **Theorem 5** of multistate.rst, the last sentence: in best rates a rate whose move was never seen is 0, out of any state in which some gap
starts. (The rates out of the others enter no chance.) -/
theorem visits_final_unseen_zero {may : S → S → Prop} (hmay : ∀ a b, b ≠ a → may a b → Final may b) {g : ρ → Gap S} {n : ρ → ℝ}
    (hg : ∀ i, (g i).Legal may) (hn : ∀ i, 0 < n i) {q : S → S → ℝ} (hb : IsBest may g n q) {a b : S} (hab : b ≠ a)
    (hstart : ∃ i, (g i).start = a) (hun : ¬ SeenMove g a b) : q a b = 0 := by
  classical
  obtain ⟨hq, hbest⟩ := hb
  by_contra hne
  have hpos0 : 0 < q a b := lt_of_le_of_ne (hq.1 a b) (Ne.symm hne)
  have hone : Allowed may fun a b => if may a b then 1 else 0 :=
    ⟨fun a b => by dsimp only; split_ifs <;> norm_num, fun a b h => ite_eq_right h⟩
  have hpos : 0 < likAll g n q := by
    refine lt_of_lt_of_le ?_ (hbest _ hone)
    rw [likAll_eq hmay hone]
    exact Finset.prod_pos fun a _ => (ofState_pos_iff hg hn (hone.1 a)).mpr fun b h => by simp [(seen_allowed hg h).2]
  rw [likAll_eq hmay hq] at hpos
  have hfac : ∀ c, 0 < ofState g n c (q c) := fun c => lt_of_le_of_ne (ofState_nonneg hg (hq.1 c)) fun h0 =>
    hpos.ne' (Finset.prod_eq_zero (Finset.mem_univ c) h0.symm)
  set r := Function.update (q a) b 0
  have hr : ∀ c, 0 ≤ r c := fun c => by
    by_cases hc : c = b
    · subst hc; simp [r]
    · simpa [r, hc] using hq.1 a c
  have hq' : Allowed may (Function.update q a r) := by
    constructor
    · intro c d
      by_cases hc : c = a
      · subst hc; rw [Function.update_self]; exact hr d
      · rw [Function.update_of_ne hc]; exact hq.1 c d
    · intro c d hcd
      by_cases hc : c = a
      · subst hc; rw [Function.update_self]
        by_cases hd : d = b
        · subst hd; simp [r]
        · simpa [r, hd] using hq.2 c d hcd
      · rw [Function.update_of_ne hc]; exact hq.2 c d hcd
  have hsum : rowSum a r < rowSum a (q a) := by
    refine Finset.sum_lt_sum (fun c _ => ?_) ⟨b, Finset.mem_univ _, by simp [r, hab, hpos0]⟩
    split_ifs
    · exact le_rfl
    · by_cases hc : c = b
      · subst hc; simp [r, hpos0.le]
      · simp [r, hc]
  -- some gap from here says that a unit stayed
  obtain ⟨i₀, hs₀, hi₀⟩ : ∃ i, (g i).start = a ∧ ((∃ t, g i = .visit a a t) ∨ ∃ b t, 0 < t ∧ g i = .timed a b t) := by
    have hstay : SeenToStay g a := by
      by_cases hs : ∃ b, SeenMove g a b
      · exact (visits_final_best_iff hmay hg hn).mp ⟨q, hq, hbest⟩ a hs
      · obtain ⟨i, hi⟩ := hstart
        refine ⟨i, Or.inl ?_⟩
        have hm : ∀ b, (g i).move ≠ some b := fun b h => hs ⟨b, i, hi, h⟩
        revert hi hm
        cases g i with
        | visit c d t =>
          rintro rfl hm
          by_cases hd : d = c
          · subst hd; exact ⟨t, rfl⟩
          · exact absurd (by simp [Gap.move, hd]) (hm d)
        | timed c d t => intro _ hm; exact absurd rfl (hm d)
    obtain ⟨i, hi⟩ := hstay
    exact ⟨i, by rcases hi with ⟨t, h⟩ | ⟨b, t, -, h⟩ <;> rw [h] <;> rfl, hi⟩
  have hseenpos : ∀ i, (g i).start = a → ∀ c, (g i).move = some c → 0 < q a c := fun i hi c hc =>
    (ofState_pos_iff hg hn (hq.1 a)).mp (hfac a) c ⟨i, hi, hc⟩
  have hmv : ∀ i, (g i).start = a → ∀ c, (g i).move = some c → r c = q a c := fun i hi c hc => by
    have : c ≠ b := fun h => hun ⟨i, hi, h ▸ hc⟩
    simp [r, this]
  have hlt : ofState g n a (q a) < ofState g n a r := by
    refine prod_lt (fun i => rpow_nonneg (row_nonneg (hg i) (hq.1 a)) _) (fun i => rpow_le_rpow (row_nonneg (hg i) (hq.1 a))
      (row_mono (hg i) (hq.1 a) (hmv i i.2) (by rw [i.2]; exact hsum.le)).1 (hn i).le)
      (fun i => rpow_pos_of_pos ((row_pos_iff (hg i)).mpr fun c hc => by rw [hmv i i.2 c hc]; exact hseenpos i i.2 c hc) _)
      (i := ⟨i₀, hs₀⟩) ?_
    refine rpow_lt_rpow (row_nonneg (hg i₀) (hq.1 a)) ?_ (hn i₀)
    refine (row_mono (hg i₀) (hq.1 a) (hmv i₀ hs₀) (by rw [hs₀]; exact hsum.le)).2 (by rw [hs₀]; exact hsum) (hseenpos i₀ hs₀) ?_
    rw [hs₀]; exact hi₀
  refine absurd (hbest _ hq') (not_le.mpr ?_)
  rw [likAll_eq hmay hq, likAll_eq hmay hq', ← Finset.mul_prod_erase _ _ (Finset.mem_univ a),
    ← Finset.mul_prod_erase _ (fun c => ofState g n c (Function.update q a r c)) (Finset.mem_univ a), Function.update_self]
  have h2 : ∏ c ∈ Finset.univ.erase a, ofState g n c (Function.update q a r c) = ∏ c ∈ Finset.univ.erase a, ofState g n c (q c) :=
    Finset.prod_congr rfl fun c hc => by rw [Function.update_of_ne (Finset.ne_of_mem_erase hc)]
  rw [h2]
  exact mul_lt_mul_of_pos_right hlt (Finset.prod_pos fun c _ => hfac c)

/-- **Theorem 5** of multistate.rst, the clause on states in which no gap starts: any allowed rates out of such a state are as good, so that they are 0 in some
best rates, and not in all. -/
theorem visits_final_free {may : S → S → Prop} (hmay : ∀ a b, b ≠ a → may a b → Final may b) {g : ρ → Gap S} {n : ρ → ℝ} {q q' : S → S → ℝ}
    (hb : IsBest may g n q) (hq' : Allowed may q') (h : ∀ a, (∃ i, (g i).start = a) → q' a = q a) : IsBest may g n q' := by
  refine ⟨hq', fun p hp => (hb.2 p hp).trans (le_of_eq ?_)⟩
  exact Finset.prod_congr rfl fun i _ => by rw [lik_eq_row hmay hb.1, lik_eq_row hmay hq', h _ ⟨i, rfl⟩]

end Surpyval.MultistateVisits

#print axioms Surpyval.MultistateVisits.visits_final_best_iff
#print axioms Surpyval.MultistateVisits.visits_final_unseen_zero
#print axioms Surpyval.MultistateVisits.visits_final_free
