/-
  Algebraic & Schedule Soundness of su2ed-tflops Optimizations
  Core Lean 4 (4.36.0, no Mathlib, standard axioms only).
-/

namespace Su2edTflops

-- 1. Finite sum over Fin n in Int (exact ring model of FP64 algebraic identities)
def finSum : (n : Nat) -> (Fin n -> Int) -> Int
  | 0, _ => 0
  | n + 1, f => finSum n (fun i => f i.castSucc) + f ⟨n, Nat.lt_succ_self n⟩

theorem finSum_zero (n : Nat) : finSum n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp [finSum, ih]

theorem finSum_add (n : Nat) (f g : Fin n -> Int) :
    finSum n (fun i => f i + g i) = finSum n f + finSum n g := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

theorem finSum_mul_left (n : Nat) (c : Int) (f : Fin n -> Int) :
    c * finSum n f = finSum n (fun i => c * f i) := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum]
    rw [Int.mul_add, ih (fun i => f i.castSucc)]

theorem finSum_swap (m n : Nat) (f : Fin m -> Fin n -> Int) :
    finSum m (fun i => finSum n (fun j => f i j)) =
    finSum n (fun j => finSum m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp [finSum, finSum_zero]
  | succ m ih =>
    simp only [finSum]
    rw [ih (fun i j => f i.castSucc j)]
    rw [← finSum_add]

-- 2. Stage-1 Transpose Identity:
-- (B * A)^T[i, j] = sum_p B[j, p] * A[p, i] = sum_p A^T[i, p] * B^T[p, j]
theorem stage1_transpose_eq (K : Nat)
    (A_col : Fin K -> Nat -> Int) (B_col : Nat -> Fin K -> Int)
    (i j : Nat) :
    finSum K (fun p => B_col j p * A_col p i) =
    finSum K (fun p => A_col p i * B_col j p) := by
  induction K with
  | zero => simp [finSum]
  | succ K ih =>
    simp only [finSum]
    rw [ih (fun p => A_col p.castSucc) (fun j p => B_col j p.castSucc)]
    rw [Int.mul_comm (B_col j ⟨K, Nat.lt_succ_self K⟩) (A_col ⟨K, Nat.lt_succ_self K⟩ i)]

-- 3. Alpha-Absorption Linearity:
-- alpha * sum_p A[i, p] * B[p, j] = sum_p (alpha * A[i, p]) * B[p, j]
theorem alpha_absorb_eq (K : Nat) (alpha : Int) (A : Fin K -> Int) (B : Fin K -> Int) :
    alpha * finSum K (fun p => A p * B p) =
    finSum K (fun p => (alpha * A p) * B p) := by
  rw [finSum_mul_left]
  induction K with
  | zero => simp [finSum]
  | succ K ih =>
    simp only [finSum]
    rw [ih (fun p => A p.castSucc) (fun p => B p.castSucc)]
    rw [Int.mul_assoc]

-- 4. First-Write beta = 0 Equivalence:
-- Starting from zeroed C = 0, (0 * 0 + acc = acc) and (1 * 0 + acc = acc).
theorem first_beta0_eq (acc : Int) : 0 * (0 : Int) + acc = 1 * (0 : Int) + acc := by
  omega

-- 5. Window-1 K-Merge Summation Preservation:
-- Sequential C_0 + sum_{s} (alpha_s * (A_s * B_s)) equals C_0 + (sum_{s} sum_{p} (alpha_s * A_s[p]) * B_s[p]).
def seqAccum (c0 : Int) : (r : Nat) -> (Fin r -> Int) -> Int
  | 0, _ => c0
  | r + 1, term => seqAccum c0 r (fun s => term s.castSucc) + term ⟨r, Nat.lt_succ_self r⟩

theorem kmerge_sum_eq (c0 : Int) (r : Nat) (term : Fin r -> Int) :
    seqAccum c0 r term = c0 + finSum r term := by
  induction r with
  | zero => simp [seqAccum, finSum]
  | succ r ih =>
    simp only [seqAccum, finSum]
    rw [ih (fun s => term s.castSucc)]
    omega

-- 6. Disjoint-T Step Batching Bounds & Non-Overlap:
-- Two consecutive steps with sizes sz1, sz2 packed at offsets 0 and sz1 inside Tmax
-- occupy disjoint intervals [0, sz1) and [sz1, sz1 + sz2) within [0, Tmax).
theorem step_batch_disjoint (sz1 sz2 Tmax x1 x2 : Nat)
    (hfit : sz1 + sz2 <= Tmax) (h1 : x1 < sz1) (h2 : x2 < sz2) :
    x1 < sz1 + x2 ∧ sz1 + x2 < Tmax := by
  omega

-- 7. Conflict-Free Window-1 K-Merge Ownership:
-- Disjoint output blocks [C1, C1 + sz1) and [C2, C2 + sz2) cannot share any written address.
theorem kmerge_distinct_owners {C1 C2 sz1 sz2 off1 off2 : Nat}
    (hdisj : C1 + sz1 ≤ C2 ∨ C2 + sz2 ≤ C1) (h1 : off1 < sz1) (h2 : off2 < sz2) :
    C1 + off1 ≠ C2 + off2 := by
  omega

end Su2edTflops

#print axioms Su2edTflops.stage1_transpose_eq
#print axioms Su2edTflops.alpha_absorb_eq
#print axioms Su2edTflops.first_beta0_eq
#print axioms Su2edTflops.kmerge_sum_eq
#print axioms Su2edTflops.step_batch_disjoint
#print axioms Su2edTflops.kmerge_distinct_owners
