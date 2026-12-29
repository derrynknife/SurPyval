import SurpyvalProofs.LimitedShareSteps

/-!
# The best step in a formula

Lemma 1 of `docs/proofs/limited_share.rst`, and the number that the code compares a fit with: `v^A (w - v)^B w^D (1 - v)^E (1 - w)^H`.
-/

open Real Set Filter Topology

namespace Surpyval.LimitedShareBest

open FirstPageLaw FirstPageRows LimitedShareRows LimitedShareSteps

/-- `e` is the earliest of the ends of the failed rows. -/
structure FirstEnd (D : ShareData) (e : ℝ) : Prop where
  there : ∃ row ∈ D.failed, ∃ l : EReal, row.seen = .within l (e : EReal)
  first : ∀ row ∈ D.failed, ∀ (l : EReal) (r : ℝ), row.seen = .within l (r : EReal) → e ≤ r

lemma FirstEnd.mem {D : ShareData} {e : ℝ} (h : FirstEnd D e) : e ∈ endsOf D := by
  obtain ⟨row, hr, l, hs⟩ := h.there
  exact mem_endsOf.mpr (Or.inl ⟨row, hr, (rowEnds_eq hs).1⟩)

/-! ### Products of powers -/

lemma prod_nonneg_of {ι : Type*} {l : List ι} {f : ι → ℝ} (h : ∀ i ∈ l, 0 ≤ f i) : 0 ≤ (l.map f).prod := List.prod_nonneg fun x hx => by
  obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hx; exact h i hi

lemma prod_le_of {ι : Type*} {l : List ι} {f g : ι → ℝ} (h0 : ∀ i ∈ l, 0 ≤ f i) (h : ∀ i ∈ l, f i ≤ g i) : (l.map f).prod ≤ (l.map g).prod := by
  induction l with
  | nil => simp
  | cons i l ih =>
    simp only [List.map_cons, List.prod_cons]
    have i1 := h0 i List.mem_cons_self
    have i2 := h i List.mem_cons_self
    exact mul_le_mul i2 (ih (fun j hj => h0 j (List.mem_cons_of_mem _ hj)) fun j hj => h j (List.mem_cons_of_mem _ hj)) (prod_nonneg_of fun j hj => h0 j (List.mem_cons_of_mem _ hj)) (i1.trans i2)

lemma prod_zero_of {ι : Type*} {l : List ι} {f : ι → ℝ} {i : ι} (hi : i ∈ l) (h : f i = 0) : (l.map f).prod = 0 := List.prod_eq_zero (h ▸ List.mem_map_of_mem hi)

/-- The chance of a failed row under a step. -/
lemma rowChance_step {row : TimeRow} {l : EReal} {r s v w : ℝ} (h : row.seen = .within l (r : EReal)) : rowChance (step s v w) row = step s v w r - shareAt (step s v w) l := by unfold rowChance; rw [h]; rfl

lemma step_mem {s v w y : ℝ} (h0 : 0 ≤ v) (hvw : v ≤ w) (_h1 : w ≤ 1) : 0 ≤ step s v w y ∧ step s v w y ≤ w := by
  unfold step; split_ifs <;> constructor <;> linarith

lemma step_mono {s v w x y : ℝ} (h0 : 0 ≤ v) (hvw : v ≤ w) (h : x ≤ y) : step s v w x ≤ step s v w y := by
  rcases lt_or_ge x s with a | a
  · unfold step; rw [ite_eq_left a]; split_ifs <;> linarith
  · rcases eq_or_lt_of_le h with rfl | h
    · exact le_rfl
    · have : step s v w y = w := by unfold step; rw [ite_eq_right (not_lt.mpr (a.trans h.le)), ite_eq_right (ne_of_gt (a.trans_lt h))]
      rw [this]; unfold step; split_ifs <;> linarith

lemma shareAt_step_nonneg {s v w : ℝ} (h0 : 0 ≤ v) (hvw : v ≤ w) (_h1 : w ≤ 1) (l : EReal) : 0 ≤ shareAt (step s v w) l := by
  induction l with
  | bot => simp
  | top => simp
  | coe y => exact (step_mem h0 hvw _h1).1

/-- A chance under a step is not below 0. -/
lemma rowChance_nonneg {row : TimeRow} (h : FailedRow row) (he : ¬row.Exact) {s v w : ℝ} (h0 : 0 ≤ v) (hvw : v ≤ w) (h1 : w ≤ 1) : 0 ≤ rowChance (step s v w) row := by
  obtain ⟨-, l, r, hs, hlr, hl⟩ := failed_shape h he
  rw [rowChance_step hs]
  rcases hl with rfl | ⟨y, rfl⟩
  · simpa using (step_mem (y := r) h0 hvw h1).1
  · have := step_mono (s := s) h0 hvw (EReal.coe_lt_coe_iff.mp hlr).le
    simpa using this

/-- **Lemma 1** of limited_share.rst, the first sentence: if some failed row starts after the earliest end `e_m`, `S = -∞`: every step has the likelihood 0. -/
theorem limited_share_no_step {D : ShareData} (hD : D.Legal) (hE : NoExact D) {em : ℝ} (hm : FirstEnd D em) (hl : ∃ row ∈ D.failed, ∃ l r : ℝ, row.seen = .within (l : EReal) (r : EReal) ∧ em < l) : bestStep D = 0 := by
  obtain ⟨s, -, v, w, h0, hvw, h1, e⟩ := (bestStep_greatest hD ⟨em, hm.mem⟩).1
  rw [e]
  obtain ⟨row, hr, l, r, hs, hlt⟩ := hl
  obtain ⟨row', hr', l', hs'⟩ := hm.there
  have hne : row.n ≠ 0 := (hD.1 row hr).1.1.ne'
  have hne' : row'.n ≠ 0 := (hD.1 row' hr').1.1.ne'
  unfold shareChance
  have hlr : l < r := by
    have := (hD.1 row hr).1.2; rw [hs] at this
    exact EReal.coe_lt_coe_iff.mp this.1
  by_cases hsm : s ≤ em
  · -- the row that starts after `e_m` has the same share at both ends
    have : rowChance (step s v w) row = 0 := by
      rw [rowChance_step hs]; simp only [shareAt_coe]; unfold step
      simp [not_lt.mpr (by linarith : s ≤ r), not_lt.mpr (by linarith : s ≤ l), (by linarith : r ≠ s) , (by linarith : l ≠ s)]
    rw [prod_zero_of hr (by rw [this, zero_rpow hne]), zero_mul]
  · -- the row that ends at `e_m` has none
    have h2 : step s v w em = 0 := by unfold step; simp [not_le.mp hsm]
    have : rowChance (step s v w) row' = 0 := by
      have h3 := rowChance_nonneg (hD.1 row' hr') (hE row' hr') (s := s) h0 hvw h1
      rw [rowChance_step hs', h2] at h3 ⊢
      linarith [shareAt_step_nonneg (s := s) h0 hvw h1 l']
    rw [prod_zero_of hr' (by rw [this, zero_rpow hne']), zero_mul]

/-- **Lemma 1** of limited_share.rst, the second: otherwise the best step at `e_m` has the value `S`. -/
theorem limited_share_step_at {D : ShareData} (hD : D.Legal) (hE : NoExact D) {em : ℝ} (hm : FirstEnd D em) (hl : ∀ row ∈ D.failed, ∀ l r : ℝ, row.seen = .within (l : EReal) (r : EReal) → l ≤ em) :
    ∃ v w : ℝ, 0 ≤ v ∧ v ≤ w ∧ w ≤ 1 ∧ bestStep D = shareChance D (step em v w) := by
  have hbest := bestStep_greatest hD ⟨em, hm.mem⟩
  obtain ⟨s, hs, v, w, h0, hvw, h1, e⟩ := hbest.1
  have hw0 : 0 ≤ w := h0.trans hvw
  -- the best step at `e_m` is no better than the best of all
  have upper : ∀ v w : ℝ, 0 ≤ v → v ≤ w → w ≤ 1 → shareChance D (step em v w) ≤ bestStep D := fun v w a b c => hbest.2 ⟨em, hm.mem, v, w, a, b, c, rfl⟩
  have run_nonneg : ∀ (s v w : ℝ), 0 ≤ v → v ≤ w → w ≤ 1 → ∀ c ∈ D.running, 0 ≤ (1 - step s v w c.1) ^ c.2 := fun s v w a b c d _ => rpow_nonneg (by linarith [(step_mem (s := s) (y := d.1) a b c).2]) _
  rcases lt_trichotomy s em with hlt | rfl | hgt
  · -- the step at `e_m` with `v = w`, and the same `w`
    refine ⟨w, w, hw0, le_rfl, h1, le_antisymm ?_ (upper w w hw0 le_rfl h1)⟩
    rw [e]
    unfold shareChance
    refine mul_le_mul (prod_le_of (fun row hr => rpow_nonneg (rowChance_nonneg (hD.1 row hr) (hE row hr) h0 hvw h1) _) fun row hr => ?_) (prod_le_of (run_nonneg s v w h0 hvw h1) fun c hc => ?_) (prod_nonneg_of (run_nonneg s v w h0 hvw h1))
      (prod_nonneg_of fun row hr => rpow_nonneg (rowChance_nonneg (hD.1 row hr) (hE row hr) hw0 le_rfl h1) _)
    · obtain ⟨hn, l, r, hs', hlr, hl'⟩ := failed_shape (hD.1 row hr) (hE row hr)
      have hr1 := hm.first row hr l r hs'
      by_cases hz : rowChance (step s v w) row = 0
      · rw [hz, zero_rpow hn.ne']; exact rpow_nonneg (rowChance_nonneg (hD.1 row hr) (hE row hr) hw0 le_rfl h1) _
      · -- it starts at `e_s` or before
        have hstart : shareAt (step em w w) l = 0 := by
          rcases hl' with rfl | ⟨y, rfl⟩
          · rfl
          · have hy : y ≤ s := by
              by_contra hys
              refine hz ?_
              rw [rowChance_step hs']; simp only [shareAt_coe]; unfold step
              have := EReal.coe_lt_coe_iff.mp hlr
              have h3 : s < y := not_le.mp hys
              simp [not_lt.mpr h3.le, not_lt.mpr (h3.trans this).le, h3.ne', (h3.trans this).ne']
            simp only [shareAt_coe]; unfold step; simp [lt_of_le_of_lt hy hlt]
        refine rpow_le_rpow (rowChance_nonneg (hD.1 row hr) (hE row hr) h0 hvw h1) ?_ hn.le
        rw [rowChance_step hs', rowChance_step hs', hstart]
        have h4 : step em w w r = w := by unfold step; simp [not_lt.mpr hr1]
        rw [h4]
        linarith [(step_mem (s := s) (y := r) h0 hvw h1).2, shareAt_step_nonneg (s := s) h0 hvw h1 l]
    · refine rpow_le_rpow (by linarith [(step_mem (s := s) (y := c.1) h0 hvw h1).2]) ?_ (hD.2 c hc).le
      by_cases h5 : c.1 < em
      · have : step em w w c.1 = 0 := by unfold step; simp [h5]
        rw [this]; linarith [(step_mem (s := s) (y := c.1) h0 hvw h1).1]
      · have h6 : s < c.1 := hlt.trans_le (not_lt.mp h5)
        have : step em w w c.1 = step s v w c.1 := by unfold step; simp [h5, not_lt.mpr h6.le, h6.ne']
        rw [this]
  · exact ⟨v, w, h0, hvw, h1, e⟩
  · -- a step after `e_m` gives the row that ends there nothing
    obtain ⟨row', hr', l', hs'⟩ := hm.there
    have : shareChance D (step s v w) = 0 := by
      have h2 : step s v w em = 0 := by unfold step; simp [hgt]
      have h4 : rowChance (step s v w) row' = 0 := by
        have h3 := rowChance_nonneg (hD.1 row' hr') (hE row' hr') (s := s) h0 hvw h1
        rw [rowChance_step hs', h2] at h3 ⊢
        linarith [shareAt_step_nonneg (s := s) h0 hvw h1 l']
      unfold shareChance
      rw [prod_zero_of hr' (by rw [h4, zero_rpow (hD.1 row' hr').1.1.ne']), zero_mul]
    refine ⟨0, 0, le_rfl, le_rfl, zero_le_one, le_antisymm ?_ (upper 0 0 le_rfl le_rfl zero_le_one)⟩
    rw [e, this]
    unfold shareChance
    exact mul_nonneg (prod_nonneg_of fun row hr => rpow_nonneg (rowChance_nonneg (hD.1 row hr) (hE row hr) le_rfl le_rfl zero_le_one) _) (prod_nonneg_of (run_nonneg em 0 0 le_rfl le_rfl zero_le_one))

/-! ## The formula -/

open Classical in
/-- `A`: the weight of the failed rows that end at `e_m`; `B`: of those that start there; `C'` (`D` of the page): of the others. -/
noncomputable def wEnd (D : ShareData) (em : ℝ) : ℝ := (D.failed.map fun row => if ∃ l, row.seen = .within l (em : EReal) then row.n else 0).sum
open Classical in
noncomputable def wStart (D : ShareData) (em : ℝ) : ℝ := (D.failed.map fun row => if ∃ r, row.seen = .within (em : EReal) r then row.n else 0).sum
open Classical in
noncomputable def wOther (D : ShareData) (em : ℝ) : ℝ := (D.failed.map fun row => if (∃ l, row.seen = .within l (em : EReal)) ∨ ∃ r, row.seen = .within (em : EReal) r then 0 else row.n).sum
open Classical in
/-- `E`: the weight of the units running at `e_m`; `H`: of those running later. -/
noncomputable def wAt (D : ShareData) (em : ℝ) : ℝ := (D.running.map fun c => if c.1 = em then c.2 else 0).sum
open Classical in
noncomputable def wLater (D : ShareData) (em : ℝ) : ℝ := (D.running.map fun c => if em < c.1 then c.2 else 0).sum

lemma prod_pow_sum {ι : Type*} (l : List ι) (f : ι → ℝ) (hf : ∀ i ∈ l, 0 ≤ f i) {x : ℝ} (hx : 0 ≤ x) : (l.map fun i => x ^ f i).prod = x ^ (l.map f).sum := by
  induction l with
  | nil => simp
  | cons i l ih =>
    have h1 : 0 ≤ (l.map f).sum := List.sum_nonneg fun y hy => by obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hy; exact hf j (List.mem_cons_of_mem _ hj)
    rw [List.map_cons, List.prod_cons, List.map_cons, List.sum_cons, ih fun j hj => hf j (List.mem_cons_of_mem _ hj), rpow_add_of_nonneg hx (hf i List.mem_cons_self) h1]

lemma prod_mul_map {ι : Type*} (l : List ι) (f g : ι → ℝ) : (l.map fun i => f i * g i).prod = (l.map f).prod * (l.map g).prod := by
  induction l with
  | nil => simp
  | cons i l ih => simp only [List.map_cons, List.prod_cons, ih]; ring

/-- **The likelihood of a step at `e_m`**, where no failed row starts after it: `v^A (w - v)^B w^D (1 - v)^E (1 - w)^H`. So `S` is its highest value over `0 ≤ v ≤ w ≤ 1`, which the code compares a fit with. -/
theorem limited_share_step_value {D : ShareData} (hD : D.Legal) (hE : NoExact D) {em : ℝ} (hm : FirstEnd D em) (hl : ∀ row ∈ D.failed, ∀ l r : ℝ, row.seen = .within (l : EReal) (r : EReal) → l ≤ em) {v w : ℝ} (h0 : 0 ≤ v) (hvw : v ≤ w) (h1 : w ≤ 1) :
    shareChance D (step em v w) = v ^ wEnd D em * (w - v) ^ wStart D em * w ^ wOther D em * (1 - v) ^ wAt D em * (1 - w) ^ wLater D em := by
  classical
  have nn : ∀ row ∈ D.failed, 0 ≤ row.n := fun row hr => (hD.1 row hr).1.1.le
  have nn' : ∀ c ∈ D.running, 0 ≤ c.2 := fun c hc => (hD.2 c hc).le
  have p1 : (D.failed.map fun row => rowChance (step em v w) row ^ row.n).prod = v ^ wEnd D em * (w - v) ^ wStart D em * w ^ wOther D em := by
    unfold wEnd wStart wOther
    rw [← prod_pow_sum _ _ (fun row hr => by split_ifs; exacts [nn row hr, le_rfl]) h0, ← prod_pow_sum _ _ (fun row hr => by split_ifs; exacts [nn row hr, le_rfl]) (by linarith : 0 ≤ w - v),
      ← prod_pow_sum _ _ (fun row hr => by split_ifs; exacts [le_rfl, nn row hr]) (h0.trans hvw), ← prod_mul_map, ← prod_mul_map]
    refine congrArg List.prod (List.map_congr_left fun row hr => ?_)
    obtain ⟨hn, l, r, hs, hlr, hl'⟩ := failed_shape (hD.1 row hr) (hE row hr)
    have hr1 := hm.first row hr l r hs
    rw [rowChance_step hs]
    have q1 : (∃ l', row.seen = .within l' (em : EReal)) ↔ r = em := by
      rw [hs]; constructor
      · rintro ⟨l', h⟩; injection h with _ h; exact EReal.coe_eq_coe_iff.mp h
      · rintro rfl; exact ⟨l, rfl⟩
    have q2 : (∃ r', row.seen = .within (em : EReal) r') ↔ l = em := by
      rw [hs]; constructor
      · rintro ⟨r', h⟩; injection h
      · rintro rfl; exact ⟨r, rfl⟩
    rw [q1, q2]
    rcases eq_or_lt_of_le hr1 with hre | hre
    · -- it ends at `e_m`, and starts before
      have hstart : shareAt (step em v w) l = 0 := by
        rcases hl' with rfl | ⟨y, rfl⟩
        · rfl
        · have : y < em := by rw [hre]; exact EReal.coe_lt_coe_iff.mp hlr
          simp only [shareAt_coe]; unfold step; simp [this]
      have hne : l ≠ em := by rintro rfl; rw [hre] at hlr; exact lt_irrefl _ hlr
      have hval : step em v w r = v := by unfold step; simp [← hre]
      rw [hstart, hval]; simp [← hre, hne]
    · have hval : step em v w r = w := by unfold step; simp [not_lt.mpr hre.le, hre.ne']
      rw [hval]
      rcases hl' with rfl | ⟨y, rfl⟩
      · simp [hre.ne']
      · have hy := hl row hr y r hs
        rcases eq_or_lt_of_le hy with rfl | hy
        · have : step y v w y = v := by unfold step; simp
          simp [this, hre.ne']
        · have : step em v w y = 0 := by unfold step; simp [hy]
          simp [this, hre.ne', hy.ne]
  have p2 : (D.running.map fun c => (1 - step em v w c.1) ^ c.2).prod = (1 - v) ^ wAt D em * (1 - w) ^ wLater D em := by
    unfold wAt wLater
    rw [← prod_pow_sum _ _ (fun c hc => by split_ifs; exacts [nn' c hc, le_rfl]) (by linarith : 0 ≤ 1 - v), ← prod_pow_sum _ _ (fun c hc => by split_ifs; exacts [nn' c hc, le_rfl]) (by linarith : 0 ≤ 1 - w), ← prod_mul_map]
    refine congrArg List.prod (List.map_congr_left fun c hc => ?_)
    unfold step
    rcases lt_trichotomy c.1 em with h | h | h
    · simp [h, h.ne, not_lt.mpr h.le]
    · simp [h]
    · simp [h, h.ne', not_lt.mpr h.le]
  unfold shareChance
  rw [p1, p2]; ring

/-- **Its log has no lower peak**: it is concave. -/
theorem limited_share_step_concave {A B C E H : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) (hC : 0 ≤ C) (hE : 0 ≤ E) (hH : 0 ≤ H) :
    ConcaveOn ℝ {q : ℝ × ℝ | 0 < q.1 ∧ q.1 < q.2 ∧ q.2 < 1} fun q => A * log q.1 + B * log (q.2 - q.1) + C * log q.2 + E * log (1 - q.1) + H * log (1 - q.2) := by
  have hconv : Convex ℝ {q : ℝ × ℝ | 0 < q.1 ∧ q.1 < q.2 ∧ q.2 < 1} := by
    rintro ⟨x1, x2⟩ ⟨a1, a2, a3⟩ ⟨y1, y2⟩ ⟨b1, b2, b3⟩ s t hs ht hst
    simp only at a1 a2 a3 b1 b2 b3
    change 0 < s * x1 + t * y1 ∧ s * x1 + t * y1 < s * x2 + t * y2 ∧ s * x2 + t * y2 < 1
    rcases eq_or_lt_of_le hs with rfl | hs
    · obtain rfl : t = 1 := by linarith
      simp only [zero_mul, zero_add, one_mul]; exact ⟨b1, b2, b3⟩
    · have : 0 ≤ t * y1 := mul_nonneg ht b1.le
      refine ⟨by positivity, by nlinarith, by nlinarith⟩
  have key : ∀ (u v z : ℝ) (_ : ∀ q ∈ {q : ℝ × ℝ | 0 < q.1 ∧ q.1 < q.2 ∧ q.2 < 1}, 0 < u + v * q.1 + z * q.2), ConcaveOn ℝ {q : ℝ × ℝ | 0 < q.1 ∧ q.1 < q.2 ∧ q.2 < 1} fun q => log (u + v * q.1 + z * q.2) := by
    intro u v z h
    refine ⟨hconv, fun x hx y hy s t hs ht hst => ?_⟩
    have h1 := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.mpr (h x hx)) (mem_Ioi.mpr (h y hy)) hs ht hst
    have e : s • (u + v * x.1 + z * x.2) + t • (u + v * y.1 + z * y.2) = u + v * (s • x + t • y).1 + z * (s • x + t • y).2 := by
      simp only [smul_eq_mul, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd]; linear_combination u * hst
    rw [e] at h1; exact h1
  have k1 := (key 0 1 0 fun q hq => by simpa using hq.1).smul hA
  have k2 := (key 0 (-1) 1 fun q hq => by linarith [hq.2.1]).smul hB
  have k3 := (key 0 0 1 fun q hq => by linarith [hq.1, hq.2.1]).smul hC
  have k4 := (key 1 (-1) 0 fun q hq => by linarith [hq.2.1, hq.2.2]).smul hE
  have k5 := (key 1 0 (-1) fun q hq => by linarith [hq.2.2]).smul hH
  refine ((((k1.add k2).add k3).add k4).add k5).congr fun q _ => ?_
  simp only [Pi.add_apply, smul_eq_mul]
  rw [show (0 : ℝ) + 1 * q.1 + 0 * q.2 = q.1 by ring, show (0 : ℝ) + -1 * q.1 + 1 * q.2 = q.2 - q.1 by ring, show (0 : ℝ) + 0 * q.1 + 1 * q.2 = q.2 by ring, show (1 : ℝ) + -1 * q.1 + 0 * q.2 = 1 - q.1 by ring, show (1 : ℝ) + 0 * q.1 + -1 * q.2 = 1 - q.2 by ring]

end Surpyval.LimitedShareBest

#print axioms Surpyval.LimitedShareBest.limited_share_no_step
#print axioms Surpyval.LimitedShareBest.limited_share_step_at
#print axioms Surpyval.LimitedShareBest.limited_share_step_value
#print axioms Surpyval.LimitedShareBest.limited_share_step_concave
