# A 49,152-leaf tanglegram with minimum 603,898,688 crossings

The example proves γ(49,152) ≥ 603,898,688. The interval in claim.json applies to the displayed matching and trees. The unrestricted maximum remains open. The deficit from half the number of pairs is 68,800.

## Reading the witness

Run `python -I run.py` with Python 3.12 and NumPy. The last line is the exact interval. Decode the first line as follows to recover the complete parent arrays, matching and one minimizing layout within the output budget.

```python
import base64, json, zlib
with open("output.txt", "rb") as f:
    t = json.loads(zlib.decompress(base64.b64decode(json.loads(f.readline())["zlib_b64"])))
```

In each of left and right, leaves have IDs 0 through 49151. Each array entry is its node's parent ID, with −1 at the root. The default order puts the smaller child ID first. Reverse the child order at each ID in flip_left or flip_right to obtain the attaining layout. Entry i of matching gives the right leaf matched to left leaf i. The code verifies bijectivity and counts inversions in this layout.

## Why separate digit optimizations are exact

Use radices 2,2,2,3 followed by eleven 2s. The left tree reads digits from first to last, the right from last to first. A ternary choice is implemented by the binary tree ((0,1),2). For each digit i and each pair of prior tree prefixes (x before i, y after i), install a permutation π of the digit alphabet. Set yᵢ = π(xᵢ), calculating y from last to first. One can recover x from first to last. This extends the digital prefix construction of NickPlaysCrypto (desk #384) and the binary constructions in [PR #260](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/260) and [PR #294](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/294).

Score each unordered pair of matching edges +1 if the two layouts order them alike, −1 otherwise. Its sign changes with either flip at the two lowest common ancestors. Thus maximum signed agreement equals C(N,2) minus twice the minimum crossing number. See also [Czabarka, Liu and Székely](https://arxiv.org/abs/2307.04309).

For a pair of internal vertices count matching edges in the four intersections of their child sets. The coefficient of the product of the two flip signs is the determinant of that 2 by 2 count table, using nominal child orders. This follows by counting the two ways to pair opposite cells. Let the digit levels be i on the left and j on the right.

* If i < j, fixing x through i and y from j onward leaves exactly the product of the intervening radices in completions. Choose the intervening x digits, recover the rest of x forward, then recover earlier y backward. Hence cell counts are proportional to products of digit subset sizes, with determinant zero.
* If i > j, the two prefixes together already specify x before i and y from i onward, determining at most one matching edge. Again the coefficient is zero.
* If i = j, each prefix pair gives precisely the local permutation, one edge per digit. For a binary digit this yields +1 or −1. For a ternary digit, enumerate the three pairs of values. Assign each signed comparison to its left and right cherry or root according to the larger value on each side. The four coefficients are coupled through the two flip variables per prefix.

The levels have disjoint flip variables. We may therefore add the maxima of their sign bilinear forms. The program accounts for the actual parent-array order when emitting the ternary root flips.

## Certificates for each block

For a sign vector x on the rows of A, the best column choices give the sum of absolute entries in xᵀA. Reversing all signs fixes one row without loss. The ternary layer has only 16 row variables despite its 4,096 columns. The code enumerates all 32,768 representatives. SHAKE256 selects one fixed permutation table, with no sampling in the verification.

For binary layers, column repetition multiplies the maximum by the repeat count. Transposition and fixed row or column sign changes preserve it. The function oriented makes the all-positive choice attain each certified value. The following cases are indexed by the smaller dimension.

* 1, 2, 4, 8 use all column patterns up to sign and enumerate the row choices.
* 16 and 24 use rows labelled by distinct p-bit words of the Walsh matrix H with entries (−1) to the binary dot product, for p = 9 and 10. The first labels are zero and the p unit vectors. Multiplying each row by its value in column t translates all column indices by XOR with t. After fixing row zero, we can thus fix all unit rows positive and enumerate every remaining sign choice. The label lists were selected by a local search. Their quality has no bearing on the verification.
* 32 uses the standard Walsh matrix. Split the input into two sign vectors of length 16, with Walsh transforms a and b. The resulting one-norm is twice the sum of the coordinatewise maxima of |a| and |b|. Each half can be negated independently. Enumerating 2¹⁵ half-vectors produces 2,261 distinct absolute spectra. All pairs of spectra give a maximum of 160.
* 64 uses the standard Walsh matrix. Orthogonality and Cauchy–Schwarz bound the one-norm by 512, attained by the exhibited signs.
* 48 repeats selected rows of the order-64 matrix. Their multiplicities have sum 48 and squared sum 64. After grouping equal rows, the signed multiplicity vector has Euclidean norm at most 8. The transform has norm at most 64 and one-norm at most 512. The computed signs attain equality.
* 96 stacks an oriented 64 block above two horizontal copies of an oriented 32 block. The triangle inequality gives 512 + 2·160, with equality at all-positive signs. The 128 block likewise stacks two oriented 64 blocks.

In digit order the maxima are

    24576 12288 9216 12372 4056 4096 3328 3072
    3072 3840 4884 6720 9216 12288 24576

They sum to 137,600. Subtracting from 1,207,934,976 and dividing by two gives 603,898,688. As a separate attainment check the inversion counter works directly on the expanded trees and matching.

All scores are integers. The int16 dot products in the sign enumerations have at most 32 terms with absolute values at most two. The wider layer sums and Walsh products use promoted integers, and the inversion count uses Python integers. The output compression is lossless. There is no numerical tolerance.
