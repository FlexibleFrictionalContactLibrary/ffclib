#pragma once

#include <vector>

#include <Eigen/SparseCore>

#include <ffclib/problem.hpp>

// Fill-reducing elimination orders of a symmetric sparse matrix A (its pattern), for its L D L^T factorization.
//
// The Schur solver (schur.hpp) also depends on the height of the elimination tree, not only on the fill: a contact
// costs the rows on the path from its velocities to the root. AMD minimizes fill only and orders a chain (a rod) almost
// sequentially, so the tree is a path through the whole chain. Nested dissection splits the graph of A by a small
// vertex separator, orders both halves recursively and the separator last; the separators form the upper levels of
// the tree, so its height is about the sum of the separator sizes along one branch (a chain: log2(n) separators).
//
//   AMD               Eigen's approximate minimum degree
//   NestedDissection  recursive level-structure bisection (George and Liu): from a pseudo-peripheral vertex, the
//                     breadth-first levels of each connected part; the level that splits the part in half, restricted
//                     to its vertices with a neighbor in the next level, is the separator. Parts with at most
//                     `kLeafSize` vertices or fewer than three levels are ordered by AMD.
//   METIS             METIS_NodeND (multilevel nested dissection); only with FFCLIB_WITH_METIS
namespace ffclib {

enum class Ordering { AMD, NestedDissection, METIS };

// order[k] = the row of A eliminated k-th. A is given by its pattern: one triangle or both (entries of either triangle
// count for both, the diagonal is ignored). Throws std::invalid_argument for Ordering::METIS without FFCLIB_WITH_METIS.
std::vector<int> eliminationOrder(const CSC& A, Ordering ordering);

}  // namespace ffclib
