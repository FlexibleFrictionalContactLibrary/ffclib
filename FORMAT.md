# ffclib file format

An ffclib file is an HDF5 file (ending `.hdf5`) with one **global frictional contact problem in the layout of
[fclib](https://github.com/FrictionalContactLibrary/fclib)** (`fclib.h`) and one optional extension: the
compliance `C` of the bilateral rows.

## Problem

With `nv` velocities, `nc` contacts and `nb` bilateral rows:

```
M v = H r + G λ + f                    balance
Gᵀ v + b + C λ = 0                     bilateral rows (C = 0: fclib's perfect constraints Gᵀ v + b = 0)
u = Hᵀ v + w                           contact velocities, per contact in the local frame (N, T1, T2)
K*_μ ∋ û_c ⊥ r_c ∈ K_μ                 per contact, K_μ = {r : ‖r_T‖ ≤ μ r_N}, û_c = u_c + (μ_c ‖u_T,c‖, 0, 0)
```

Requirements:

* `M` (nv × nv) is symmetric positive definite.
* `C` (nb × nb) is symmetric positive semidefinite (a compliance); semidefiniteness is assumed. With M ≻ 0 it makes
  the Schur complement GᵀM⁻¹G + C of the bilateral rows positive semidefinite and the convexified problem convex.
* `μ ≥ 0`; `μ = 0` is a frictionless contact.

**Symmetric matrices.** fclib does not say which triangles of `M` are stored, so the reader decides once per
matrix, for `M` and `C`, from the stored matrix A: if all nonzero entries off the diagonal lie on one side of it, A
is one triangle, mirrored: A + Aᵀ − diag A (LMGC90's files store the upper triangle of `M`). Otherwise the matrix is
the symmetric part (A + Aᵀ)/2, which is A itself for a symmetric or diagonal A (siconos's files may store an `M` that
is not symmetric). Every changed matrix comes with a warning (`Record::warnings`); the writer stores both triangles.

Further structure (bodies, articulated components) is not stored: a solver that needs it finds it in the
sparsity patterns of `M`, `H`, `G` and `C`.

## Layout

```
/fclib_global/spacedim                          int, 1 value: 3
/fclib_global/M/  H/  G/  C/                    matrix groups (see Matrix groups)
/fclib_global/vectors/f  w  mu  b               double arrays
/fclib_global/info/title  description  math_info   strings
/solution/v  l  u  r                            double arrays
/guesses/number_of_guesses                      int, 1 value: k
/guesses/1/  …  /guesses/k/                     each as /solution
```

| path | type, length | present | content |
|---|---|---|---|
| `/fclib_global/spacedim` | int, 1 | fclib always writes it | space dimension, 3 (ffclib reads only 3D problems) |
| `/fclib_global/M` | matrix, nv × nv | always | mass matrix M |
| `/fclib_global/H` | matrix, nv × 3nc | always | contact force directions H; columns 3c, 3c+1, 3c+2 belong to contact c (N, T1, T2) |
| `/fclib_global/G` | matrix, nv × nb | if nb > 0 | bilateral force directions G |
| `/fclib_global/C` | matrix, nb × nb | optional | **extension**: compliance C; absent: C = 0 |
| `/fclib_global/vectors/f` | double, nv | always | f |
| `/fclib_global/vectors/w` | double, 3nc | always | w |
| `/fclib_global/vectors/mu` | double, nc | always | μ |
| `/fclib_global/vectors/b` | double, nb | if and only if G is present | b |
| `/fclib_global/info/title`, `description`, `math_info` | string | optional | free text; `math_info` states the compliance |
| `/solution/v` | double, nv | with `/solution` | velocities v |
| `/solution/l` | double, nb | with `/solution`, if nb > 0 | bilateral percussions λ (the name `l`: see below) |
| `/solution/u` | double, 3nc | with `/solution` | contact velocities u = Hᵀv + w (written; the reader recomputes them) |
| `/solution/r` | double, 3nc | with `/solution` | contact percussions r |
| `/guesses/number_of_guesses` | int, 1 | with `/guesses` | number k of guesses |
| `/guesses/1`, …, `/guesses/k` | groups | with `/guesses` | starting points, each with the datasets of `/solution` (e.g. the producer's warm start) |

The sizes follow from the matrices, as in fclib: nv = number of columns of M, nc = (number of columns of H) / 3,
nb = number of columns of G (0 without G). The reader checks that all other lengths match.

**The name `l`.** λ is stored as `l` in `/solution` and in every guess because that is fclib's name: the member `l`
of `struct fclib_solution` ("multiplier for equality constraints"), written and read as the dataset `l` by fclib's
`write_solution`/`read_solution`. fclib's reader requires `l` whenever `/fclib_global/G` exists, so the name stays.
In C++ the member is `Solution::lambda`.

Strings are fixed-length, null-terminated scalar datasets (`H5LTmake_dataset_string`); the reader also accepts
variable-length strings (e.g. from h5py). Arrays may be chunked and compressed; HDF5 decompresses them transparently
for every reader. Groups and datasets not listed here are ignored.

## Matrix groups

A sparse matrix is a group of seven datasets, the fields of CSparse's `struct cs` (`cs.h`), which fclib's
`struct fclib_matrix` copies and writes field by field (`write_matrix` in `fclib.h`). `nz` selects one of three
storages:

| dataset | type, length | compressed columns (`nz = −1`) | compressed rows (`nz = −2`) | triplets (`nz ≥ 0`) |
|---|---|---|---|---|
| `m` | int, 1 | number of rows | number of rows | number of rows |
| `n` | int, 1 | number of columns | number of columns | number of columns |
| `nz` | int, 1 | −1 | −2 | number of triplets |
| `nzmax` | int, 1 | length of `i` and `x` | length of `i` and `x` | capacity, ≥ `nz` |
| `p` | int, n + 1 / m + 1 / nz | column pointers (n + 1) | row pointers (m + 1) | column indices (nz) |
| `i` | int, nzmax / nz | row indices | column indices | row indices |
| `x` | double, nzmax / nz | values | values | values |

All indices are 0-based and 32-bit (fclib's `int`).

* **Compressed columns** (CSC, CSparse's compressed-column form): the entries of column j are k = `p[j]`, …,
  `p[j+1] − 1`, at row `i[k]` with value `x[k]`. `p[0] = 0`, `p` is nondecreasing, and `p[n]` is the number of
  entries; `nzmax ≥ p[n]` is CSparse's allocated length, entries k ≥ `p[n]` are unused.
* **Compressed rows** (CSR, `nz = −2`): the same with rows and columns exchanged, the entries of row j are
  k = `p[j]`, …, `p[j+1] − 1`, at column `i[k]`. Equivalently, `p`, `i`, `x` are the compressed columns of Aᵀ
  (n × m), while `m` and `n` remain those of A. CSparse has no compressed rows: `nz = −2` is fclib's addition.
* **Triplets** (COO, CSparse's triplet form): entry k < nz is A(`i[k]`, `p[k]`) = `x[k]`, in any order.

For example

```
    ⎡1 0 4 0⎤
A = ⎢0 2 0 0⎥   (m = 3, n = 4, 6 entries)
    ⎣3 0 5 6⎦

compressed columns: nz = −1, nzmax = 6, p = [0 2 3 5 6],  i = [0 2 1 0 2 2], x = [1 3 2 4 5 6]
compressed rows:    nz = −2, nzmax = 6, p = [0 2 3 6],    i = [0 2 1 0 2 3], x = [1 4 2 3 5 6]
triplets:           nz = 6,  nzmax = 6, p = [0 0 1 2 2 3], i = [0 2 1 0 2 2], x = [1 3 2 4 5 6]
```

**Triplets: row `i`, column `p`.** This is CSparse's meaning (`cs.h`: `p` "column pointers (size n+1) or col
indices (size nzmax)", `i` "row indices"; `cs_entry` stores the row in `i` and the column in `p`). The comment in
fclib's `struct fclib_matrix` states the opposite for triplets (`p` row indices, `i` column indices), and fclib's test
generator fills them that way; fclib itself never computes with a triplet matrix (its merit functions pass matrices to
CSparse's `cs_gaxpy`, which accepts compressed columns only). ffclib follows CSparse; a file written with the swapped
meaning reads as Aᵀ (or fails with "index out of range" if A is not square).

**What ffclib writes and reads.** ffclib writes compressed columns with `nzmax = p[n]`, row indices sorted within each
column and no duplicates. It reads all three storages, accepts unsorted indices and sums duplicate entries (as
CSparse's `cs_compress` and `cs_dupl` do); it reads indices of any integer type and does not need `nzmax`. fclib may
add the datasets `comment`, `conditioning`, `determinant` and `rank` (`struct fclib_matrix_info`) to a matrix group;
ffclib ignores them and does not write them.

## Compatibility with fclib

* Every 3D global problem written by fclib is an ffclib problem with `C = 0`. Other groups in a file are ignored.
* fclib's reader ignores `/fclib_global/C`: it reads a compliant problem as the rigid one, which a stored
  solution then does not satisfy. Producers state the compliance in `math_info`.
* The files carry no version: the format is fclib's global problem plus `C`.
