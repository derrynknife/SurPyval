import Mathlib

/-!
# A cone of finitely many linear inequalities is made by finitely many rays

The theorem of Minkowski and Weyl, as Theorem 23 (b) of `docs/proofs/frailty.rst` uses it: every member is a
vector of the lines that the cone holds and a sum, with weights that are not below 0, of extreme rays of its part
across them.
-/

open Set

namespace Surpyval.FrailtyCone

variable {κ : Type*} [Fintype κ]

/-- The sums of the vectors of `S` with weights of 0 or more. -/
def sums (S : Finset (κ → ℝ)) : Set (κ → ℝ) := {w | ∃ l : (κ → ℝ) → ℝ, (∀ v, 0 ≤ l v) ∧ w = ∑ v ∈ S, l v • v}

variable {S T : Finset (κ → ℝ)}

lemma zero_mem : (0 : κ → ℝ) ∈ sums S := ⟨fun _ => 0, fun _ => le_rfl, by simp⟩

lemma add_mem {x y : κ → ℝ} (hx : x ∈ sums S) (hy : y ∈ sums S) : x + y ∈ sums S := by
  obtain ⟨l, hl, rfl⟩ := hx
  obtain ⟨k, hk, rfl⟩ := hy
  exact ⟨fun v => l v + k v, fun v => add_nonneg (hl v) (hk v), by simp only [add_smul, Finset.sum_add_distrib]⟩

lemma smul_mem {x : κ → ℝ} (hx : x ∈ sums S) {t : ℝ} (ht : 0 ≤ t) : t • x ∈ sums S := by
  obtain ⟨l, hl, rfl⟩ := hx
  exact ⟨fun v => t * l v, fun v => mul_nonneg ht (hl v), by simp only [Finset.smul_sum, smul_smul]⟩

lemma self_mem {v : κ → ℝ} (hv : v ∈ S) : v ∈ sums S := by
  classical
  refine ⟨fun u => if u = v then 1 else 0, fun u => by dsimp only; split_ifs <;> norm_num, ?_⟩
  simp [Finset.sum_ite_eq', hv]

lemma sum_mem {ι : Type*} (s : Finset ι) {f : ι → κ → ℝ} (h : ∀ i ∈ s, f i ∈ sums S) : ∑ i ∈ s, f i ∈ sums S := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using zero_mem
  | insert i s hi ih =>
    rw [Finset.sum_insert hi]
    exact add_mem (h i (by simp)) (ih fun j hj => h j (by simp [hj]))

lemma sums_le (h : ∀ v ∈ S, v ∈ sums T) : sums S ⊆ sums T := by
  rintro w ⟨l, hl, rfl⟩
  exact sum_mem _ fun v hv => smul_mem (h v hv) (hl v)

/-- One inequality more. -/
lemma cut (S : Finset (κ → ℝ)) (a : κ → ℝ) : ∃ T, sums T = {w ∈ sums S | 0 ≤ a ⬝ᵥ w} := by
  classical
  set P := S.filter fun v => 0 < a ⬝ᵥ v
  set N := S.filter fun v => a ⬝ᵥ v < 0
  set Z := S.filter fun v => a ⬝ᵥ v = 0
  set T := Z ∪ P ∪ (P ×ˢ N).image fun q => (a ⬝ᵥ q.1) • q.2 - (a ⬝ᵥ q.2) • q.1 with hT
  have split (f : (κ → ℝ) → κ → ℝ) : ∑ v ∈ S, f v = ∑ v ∈ Z, f v + ∑ v ∈ P, f v + ∑ v ∈ N, f v := by
    simp only [Z, P, N, Finset.sum_filter]
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun v _ => ?_
    rcases lt_trichotomy (a ⬝ᵥ v) 0 with h | h | h
    · simp [h, h.ne, h.not_gt]
    · simp [h]
    · simp [h, h.ne', h.not_gt]
  have dot (l : (κ → ℝ) → ℝ) (R : Finset (κ → ℝ)) : a ⬝ᵥ ∑ v ∈ R, l v • v = ∑ v ∈ R, l v * (a ⬝ᵥ v) := by
    rw [dotProduct_sum]; simp only [dotProduct_smul, smul_eq_mul]
  refine ⟨T, Subset.antisymm ?_ ?_⟩
  · -- every one of the new vectors is in the cone
    have mem : ∀ v ∈ T, v ∈ sums S ∧ 0 ≤ a ⬝ᵥ v := by
      intro v hv
      simp only [hT, Finset.mem_union, Finset.mem_image, Finset.mem_product, Prod.exists] at hv
      rcases hv with (hv | hv) | ⟨p, n, ⟨hp, hn⟩, rfl⟩
      · have := Finset.mem_filter.mp hv; exact ⟨self_mem this.1, this.2.ge⟩
      · have := Finset.mem_filter.mp hv; exact ⟨self_mem this.1, this.2.le⟩
      · have hp := Finset.mem_filter.mp hp
        have hn := Finset.mem_filter.mp hn
        constructor
        · rw [sub_eq_add_neg, ← neg_smul]
          exact add_mem (smul_mem (self_mem hn.1) hp.2.le) (smul_mem (self_mem hp.1) (by linarith [hn.2]))
        · rw [dotProduct_sub, dotProduct_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul, mul_comm, sub_self]
    rintro w ⟨l, hl, rfl⟩
    refine ⟨sum_mem _ fun v hv => smul_mem (mem v hv).1 (hl v), ?_⟩
    rw [dot]
    exact Finset.sum_nonneg fun v hv => mul_nonneg (hl v) (mem v hv).2
  · rintro w ⟨⟨l, hl, rfl⟩, hw⟩
    have inZ : ∀ v ∈ Z, v ∈ sums T := fun v hv => self_mem (by simp [hT, hv])
    have inP : ∀ v ∈ P, v ∈ sums T := fun v hv => self_mem (by simp [hT, hv])
    have inQ : ∀ p ∈ P, ∀ n ∈ N, (a ⬝ᵥ p) • n - (a ⬝ᵥ n) • p ∈ sums T := fun p hp n hn => self_mem (by
      simp only [hT, Finset.mem_union, Finset.mem_image, Finset.mem_product, Prod.exists]
      exact Or.inr ⟨p, n, ⟨hp, hn⟩, rfl⟩)
    set A := ∑ v ∈ P, l v * (a ⬝ᵥ v) with hA
    set B := ∑ v ∈ N, l v * -(a ⬝ᵥ v) with hB
    have A0 : 0 ≤ A := Finset.sum_nonneg fun v hv => mul_nonneg (hl v) (Finset.mem_filter.mp hv).2.le
    have nB : ∀ v ∈ N, 0 ≤ l v * -(a ⬝ᵥ v) := fun v hv =>
      mul_nonneg (hl v) (by linarith [(Finset.mem_filter.mp hv).2])
    have B0 : 0 ≤ B := Finset.sum_nonneg nB
    have BA : B ≤ A := by
      rw [split fun v => l v • v, dotProduct_add, dotProduct_add, dot, dot, dot] at hw
      have z : ∑ v ∈ Z, l v * (a ⬝ᵥ v) = 0 := Finset.sum_eq_zero fun v hv => by
        rw [(Finset.mem_filter.mp hv).2, mul_zero]
      have b : ∑ v ∈ N, l v * (a ⬝ᵥ v) = -B := by rw [hB, ← Finset.sum_neg_distrib]; simp
      rw [z, b] at hw; linarith
    rw [split fun v => l v • v]
    have hZ : ∑ v ∈ Z, l v • v ∈ sums T := sum_mem _ fun v hv => smul_mem (inZ v hv) (hl v)
    rcases B0.eq_or_lt with h0 | h0
    · have e : ∑ v ∈ N, l v • v = 0 := Finset.sum_eq_zero fun v hv => by
        have := (Finset.sum_eq_zero_iff_of_nonneg nB).mp (hB.symm.trans h0.symm) v hv
        rcases mul_eq_zero.mp this with h | h
        · rw [h, zero_smul]
        · linarith [(Finset.mem_filter.mp hv).2]
      rw [e, add_zero]
      exact add_mem hZ (sum_mem _ fun v hv => smul_mem (inP v hv) (hl v))
    · have Ap : 0 < A := h0.trans_le BA
      have key : ∑ v ∈ P, l v • v + ∑ v ∈ N, l v • v = ∑ v ∈ P, (l v * (1 - B / A)) • v +
          ∑ p ∈ P, ∑ n ∈ N, (l p * l n / A) • ((a ⬝ᵥ p) • n - (a ⬝ᵥ n) • p) := by
        have e1 : ∑ p ∈ P, ∑ n ∈ N, (l p * l n / A) • ((a ⬝ᵥ p) • n - (a ⬝ᵥ n) • p) =
            ∑ n ∈ N, l n • n + ∑ p ∈ P, (l p * (B / A)) • p := by
          have e2 : ∀ p ∈ P, ∑ n ∈ N, (l p * l n / A) • ((a ⬝ᵥ p) • n - (a ⬝ᵥ n) • p) =
              (l p * (a ⬝ᵥ p) / A) • ∑ n ∈ N, l n • n + (l p * (B / A)) • p := by
            intro p _
            have e3 : l p * (B / A) = ∑ n ∈ N, l p * l n / A * -(a ⬝ᵥ n) := by
              rw [hB, Finset.sum_div, Finset.mul_sum]; exact Finset.sum_congr rfl fun n _ => by ring
            rw [e3, Finset.sum_smul, Finset.smul_sum, ← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun n _ => ?_
            rw [smul_sub, smul_smul, smul_smul, smul_smul, sub_eq_add_neg, ← neg_smul]
            congr 2 <;> ring
          rw [Finset.sum_congr rfl e2, Finset.sum_add_distrib, ← Finset.sum_smul, ← Finset.sum_div, ← hA,
            div_self Ap.ne', one_smul]
        rw [e1]
        have e4 : ∑ v ∈ P, l v • v = ∑ v ∈ P, (l v * (1 - B / A)) • v + ∑ p ∈ P, (l p * (B / A)) • p := by
          rw [← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun v _ => ?_
          rw [← add_smul]; congr 1; ring
        rw [e4]; abel
      rw [add_assoc, key]
      have r : 0 ≤ 1 - B / A := by rw [sub_nonneg, div_le_one Ap]; exact BA
      exact add_mem hZ (add_mem (sum_mem _ fun v hv => smul_mem (inP v hv) (mul_nonneg (hl v) r))
        (sum_mem _ fun p hp => sum_mem _ fun n hn => smul_mem (inQ p hp n hn)
          (div_nonneg (mul_nonneg (hl p) (hl n)) Ap.le)))

/-- **Weyl's theorem**: a cone of finitely many linear inequalities is that of the sums of finitely many vectors. -/
theorem cone_generated {β : Type*} [Finite β] (a : β → κ → ℝ) :
    ∃ S : Finset (κ → ℝ), sums S = {w | ∀ i, 0 ≤ a i ⬝ᵥ w} := by
  classical
  have := Fintype.ofFinite β
  suffices h : ∀ s : Finset β, ∃ S : Finset (κ → ℝ), sums S = {w | ∀ i ∈ s, 0 ≤ a i ⬝ᵥ w} by
    obtain ⟨S, hS⟩ := h Finset.univ
    exact ⟨S, by simpa using hS⟩
  intro s
  induction s using Finset.induction_on with
  | empty =>
    refine ⟨Finset.univ.image (fun k : κ => Pi.single k (1 : ℝ)) ∪ Finset.univ.image fun k : κ => -Pi.single k (1 : ℝ), ?_⟩
    simp only [Finset.notMem_empty, false_imp_iff, implies_true, ofPred_true]
    refine eq_univ_of_forall fun w => ?_
    have e : w = ∑ k, w k • Pi.single k (1 : ℝ) := by
      ext j; simp [Finset.sum_apply, Pi.single_apply]
    rw [e]
    refine sum_mem _ fun k _ => ?_
    rcases le_total 0 (w k) with h | h
    · exact smul_mem (self_mem (by simp)) h
    · rw [← neg_smul_neg]
      exact smul_mem (self_mem (by simp)) (neg_nonneg.mpr h)
  | insert i s _ ih =>
    obtain ⟨S, hS⟩ := ih
    obtain ⟨T, hT⟩ := cut S (a i)
    refine ⟨T, ?_⟩
    rw [hT, hS]; ext w
    simp only [mem_ofPred_eq, Finset.mem_insert, forall_eq_or_imp]
    tauto

/-- `ρ` is an extreme ray of `C`: it is not 0, and where it is the sum of two members these are multiples of it. -/
def IsRay (C : Set (κ → ℝ)) (ρ : κ → ℝ) : Prop :=
  ρ ∈ C ∧ ρ ≠ 0 ∧ ∀ x ∈ C, ∀ y ∈ C, x + y = ρ → (∃ t : ℝ, 0 ≤ t ∧ x = t • ρ) ∧ ∃ t : ℝ, 0 ≤ t ∧ y = t • ρ

/-- **Minkowski's theorem**: a cone that finitely many vectors make, and that holds no line, is made by finitely
many extreme rays. -/
theorem rays_make {S : Finset (κ → ℝ)} (hp : ∀ x, x ∈ sums S → -x ∈ sums S → x = 0) :
    ∃ R : Finset (κ → ℝ), sums R = sums S ∧ ∀ ρ ∈ R, IsRay (sums S) ρ := by
  classical
  -- one with the fewest vectors
  have ex : ∃ n, ∃ R : Finset (κ → ℝ), R.card = n ∧ sums R = sums S := ⟨_, S, rfl, rfl⟩
  obtain ⟨R, hc, hR⟩ := Nat.find_spec ex
  have least : ∀ R' : Finset (κ → ℝ), sums R' = sums S → R.card ≤ R'.card := fun R' h => by
    rw [hc]; exact Nat.find_min' ex ⟨R', rfl, h⟩
  refine ⟨R, hR, fun ρ hρ => ?_⟩
  have need : ρ ∉ sums (R.erase ρ) := fun h => by
    have : sums (R.erase ρ) = sums S := by
      rw [← hR]
      refine Subset.antisymm (sums_le fun v hv => self_mem (Finset.mem_of_mem_erase hv)) (sums_le fun v hv => ?_)
      by_cases e : v = ρ
      · rw [e]; exact h
      · exact self_mem (Finset.mem_erase.mpr ⟨e, hv⟩)
    have := least _ this
    rw [Finset.card_erase_of_mem hρ] at this
    have := Finset.card_pos.mpr ⟨ρ, hρ⟩
    omega
  have in' : ∀ x, x ∈ sums (R.erase ρ) → x ∈ sums S := fun x hx => by
    rw [← hR]; exact sums_le (fun v hv => self_mem (Finset.mem_of_mem_erase hv)) hx
  have ρ0 : ρ ≠ 0 := by rintro rfl; exact need zero_mem
  have ρS : ρ ∈ sums S := by rw [← hR]; exact self_mem hρ
  refine ⟨ρS, ρ0, ?_⟩
  -- one member of a sum, by its weight on `ρ`
  have part : ∀ x ∈ sums S, ∃ t : ℝ, 0 ≤ t ∧ ∃ r ∈ sums (R.erase ρ), x = t • ρ + r := by
    intro x hx
    rw [← hR] at hx
    obtain ⟨l, hl, rfl⟩ := hx
    exact ⟨l ρ, hl ρ, _, ⟨l, hl, rfl⟩, (Finset.add_sum_erase R (fun v => l v • v) hρ).symm⟩
  intro x hx y hy hxy
  obtain ⟨s, hs, r, hr, rfl⟩ := part x hx
  obtain ⟨t, ht, q, hq, rfl⟩ := part y hy
  have e : (1 - (s + t)) • ρ = r + q := by
    rw [sub_smul, one_smul, add_smul]; nth_rewrite 1 [← hxy]; abel
  have hrq := add_mem hr hq
  have zero : r + q = 0 := by
    rcases lt_trichotomy (s + t) 1 with h | h | h
    · refine absurd ?_ need
      have := smul_mem hrq (t := (1 - (s + t))⁻¹) (inv_nonneg.mpr (by linarith))
      rwa [← e, smul_smul, inv_mul_cancel₀ (by linarith), one_smul] at this
    · rw [← e, h]; simp
    · have h1 : -ρ ∈ sums S := by
        have := smul_mem (in' _ hrq) (t := (s + t - 1)⁻¹) (inv_nonneg.mpr (by linarith))
        rw [← e, smul_smul, show (s + t - 1)⁻¹ * (1 - (s + t)) = -1 by
          rw [show 1 - (s + t) = -(s + t - 1) by ring, mul_neg, inv_mul_cancel₀ (by linarith)], neg_one_smul] at this
        exact this
      exact absurd (hp ρ ρS h1) ρ0
  have r0 : r = 0 := hp r (in' r hr) (by rw [neg_eq_of_add_eq_zero_right zero]; exact in' q hq)
  have q0 : q = 0 := by rw [r0, zero_add] at zero; exact zero
  exact ⟨⟨s, hs, by rw [r0, add_zero]⟩, ⟨t, ht, by rw [q0, add_zero]⟩⟩

/-- **The theorem of Minkowski and Weyl**, for a cone of finitely many linear inequalities, `L` the lines that it
holds and `L'` any space across them: every member is a vector of `L` and a sum of finitely many extreme rays of
the part of the cone in `L'`. -/
theorem minkowski_weyl {β : Type*} [Finite β] (a : β → κ → ℝ) {L L' : Submodule ℝ (κ → ℝ)}
    (hL : ∀ w, w ∈ L ↔ ∀ i, a i ⬝ᵥ w = 0) (hc : IsCompl L L') :
    ∃ R : Finset (κ → ℝ), (∀ ρ ∈ R, IsRay {w | w ∈ L' ∧ ∀ i, 0 ≤ a i ⬝ᵥ w} ρ) ∧
      ∀ w, (∀ i, 0 ≤ a i ⬝ᵥ w) → ∃ l ∈ L, ∃ r ∈ sums R, w = l + r := by
  classical
  obtain ⟨S, hS⟩ := cone_generated a
  -- a vector by its two parts
  have part : ∀ w, ∃ l ∈ L, ∃ r ∈ L', w = l + r := fun w => by
    have : w ∈ L ⊔ L' := by rw [hc.sup_eq_top]; trivial
    obtain ⟨l, hl, r, hr, e⟩ := Submodule.mem_sup.mp this
    exact ⟨l, hl, r, hr, e.symm⟩
  choose lin hlin across hac hsum using part
  have dots (w) (i) : a i ⬝ᵥ across w = a i ⬝ᵥ w := by
    conv_rhs => rw [hsum w]
    rw [dotProduct_add, (hL _).mp (hlin w) i, zero_add]
  have e : sums (S.image across) = {w | w ∈ L' ∧ ∀ i, 0 ≤ a i ⬝ᵥ w} := by
    refine Subset.antisymm ?_ ?_
    · rintro w ⟨l, hl, rfl⟩
      have hv : ∀ v ∈ S.image across, v ∈ L' ∧ ∀ i, 0 ≤ a i ⬝ᵥ v := fun v hv => by
        obtain ⟨u, hu, rfl⟩ := Finset.mem_image.mp hv
        have : u ∈ sums S := self_mem hu
        rw [hS] at this
        exact ⟨hac u, fun i => by rw [dots]; exact this i⟩
      refine ⟨Submodule.sum_mem _ fun v h => L'.smul_mem _ (hv v h).1, fun i => ?_⟩
      rw [dotProduct_sum]
      exact Finset.sum_nonneg fun v h => by
        rw [dotProduct_smul, smul_eq_mul]; exact mul_nonneg (hl v) ((hv v h).2 i)
    · rintro w ⟨hw, hw'⟩
      have : w ∈ sums S := by rw [hS]; exact hw'
      obtain ⟨l, hl, hwl⟩ := this
      have h1 : w = ∑ v ∈ S, l v • across v := by
        have h2 : w - ∑ v ∈ S, l v • across v = ∑ v ∈ S, l v • lin v := by
          rw [sub_eq_iff_eq_add, ← Finset.sum_add_distrib, hwl]
          exact Finset.sum_congr rfl fun v _ => by rw [← smul_add, ← hsum]
        have h3 : w - ∑ v ∈ S, l v • across v ∈ L := by
          rw [h2]; exact Submodule.sum_mem _ fun v _ => L.smul_mem _ (hlin v)
        have h4 : w - ∑ v ∈ S, l v • across v ∈ L' :=
          L'.sub_mem hw (Submodule.sum_mem _ fun v _ => L'.smul_mem _ (hac v))
        have := Submodule.disjoint_def.mp hc.disjoint _ h3 h4
        exact sub_eq_zero.mp this
      rw [h1]
      exact sum_mem _ fun v hv => smul_mem (self_mem (Finset.mem_image_of_mem _ hv)) (hl v)
  obtain ⟨R, hR, hray⟩ := rays_make (S := S.image across) (by
    intro x h1 h2
    rw [e] at h1 h2
    have : x ∈ L := (hL x).mpr fun i => le_antisymm (by have := h2.2 i; rw [dotProduct_neg] at this; linarith) (h1.2 i)
    exact Submodule.disjoint_def.mp hc.disjoint _ this h1.1)
  rw [e] at hray hR
  refine ⟨R, hray, fun w hw => ⟨lin w, hlin w, across w, ?_, hsum w⟩⟩
  rw [hR]; exact ⟨hac w, fun i => by rw [dots]; exact hw i⟩

#print axioms cone_generated
#print axioms minkowski_weyl

end Surpyval.FrailtyCone
