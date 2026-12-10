#pragma once

#include <limits>
#include <vector>

// Coloring of the contacts for parallel sweeps (solver/schur_gauss_seidel.hpp).
//
// Contact c touches the rows R_c of t = D^-1 Y r (the rows of its column block Y_c, schur.hpp): its gather reads them,
// its scatter writes them. Contacts with disjoint row sets do not interact, W_cd = Y_c^T D^-1 Y_d = 0 (each term of the
// sum belongs to a common row), so they can be updated at the same time, and in any order, with the same result. A
// coloring assigns colors so that contacts sharing a row get different colors; a sweep then updates the colors one
// after another and the contacts of one color in parallel, and it computes exactly what the sequential sweep computes
// when that visits the contacts color by color.
//
// All contacts that share row j have different colors, so every coloring has at least max_j m_j colors, m_j the
// number of contacts touching row j (row multiplicity). If one flexible body carries many contacts (a rod), all of
// them reach the root of its elimination tree, share those rows, and every contact of the body gets a color of its
// own.
//
// Relaxed coloring: rows shared by more than `interface` contacts (interface rows) are ignored, so contacts of one color
// may share them. The contacts of such a color are coupled (W_cd != 0 through the interface rows) and are updated
// together like Jacobi's method (solver/schur_gauss_seidel.hpp, Sweep::Relaxed); all other rows still separate the
// colors. On a rod the interface rows are those near the root of the elimination tree, which every contact reaches.
namespace ffclib {

// The contacts grouped by color: order[start[k]], ..., order[start[k + 1] - 1] are the contacts of color k, in
// ascending order.
struct Coloring {
    std::vector<int> order;
    std::vector<int> start{0};
    int maxMultiplicity{0};  // the largest number of contacts sharing a row: a lower bound of the number of exact colors
    int interfaceRows{0};    // rows shared by more than `interface` contacts (ignored by the coloring)

    int colors() const { return static_cast<int>(start.size()) - 1; }
};

// Greedy coloring of the contacts c = 0, ..., nc - 1 with the row sets row[offset[c]], ..., row[offset[c + 1] - 1]
// (offset has nc + 1 entries, rows are in [0, rows)): two contacts with a common row get different colors. The
// contacts are colored in the order of decreasing number of rows (ties: ascending index), each with the smallest
// color that no contact sharing one of its rows has. A contact without rows gets color 0. Rows shared by more than
// `interface` contacts are ignored (relaxed coloring, above); the default ignores none (exact coloring).
Coloring colorContacts(const std::vector<int>& offset, const std::vector<int>& row, int rows, int interface = std::numeric_limits<int>::max());

// The storage of the row sets for a sweep over groups of contacts (solver/schur_gauss_seidel.hpp), shared by the CPU and
// the GPU solver. The contacts are renumbered group by group (contact k is the contact order[k] of before; group g is
// start[g], ..., start[g + 1] - 1). Within its group, a row is exclusive to a contact if no other contact of the group
// touches it, and shared otherwise. The rows of each contact are stored exclusive first (positions offset[k], ...,
// split[k] - 1), then shared (split[k], ..., offset[k + 1] - 1), each part in the order of before; source[p] is the
// position of before of position p. The shared rows of group g are sharedRow[i], i = sharedStart[g], ...,
// sharedStart[g + 1] - 1, ascending, with their entries e = sharedEntryStart[i], ..., sharedEntryStart[i + 1] - 1:
// position sharedPosition[e] of contact sharedContact[e], in the order of the contacts. Groups of disjoint rows (an
// exact coloring) have no shared rows, and their positions keep their order.
struct GroupLayout {
    std::vector<int> order, start;
    std::vector<int> offset, split, row, source;
    std::vector<int> sharedStart, sharedRow, sharedEntryStart, sharedPosition, sharedContact;

    int groups() const { return static_cast<int>(start.size()) - 1; }
};

// The layout of the row sets (offset, row as for colorContacts) for the groups given by `order` and `start` (e.g. a
// Coloring's).
GroupLayout groupLayout(const std::vector<int>& offset, const std::vector<int>& row, int rows, const std::vector<int>& order, const std::vector<int>& start);

}  // namespace ffclib
