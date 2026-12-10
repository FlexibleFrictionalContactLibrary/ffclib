// The coloring of the contacts by their row sets (coloring.hpp):
//   1. small cases by hand: a clique (one row shared by all), a path, disjoint contacts, contacts without rows, none;
//   2. random row sets: the order is a permutation, ascending within a color, contacts of one color have disjoint rows,
//      every contact of color k > 0 shares a row with a contact of each smaller color (first fit), the multiplicity
//      is the largest number of contacts on one row and a lower bound of the colors;
//   3. the relaxed coloring: an interface at the largest multiplicity gives the exact coloring; with a lower one,
//      contacts of a color share only interface rows, and the interface rows are counted;
//   4. the group layout: positions are a permutation of the contacts' rows in group order, exclusive rows first and
//      touched by one contact of the group, the shared rows list every other position once, in contact order; an exact
//      coloring has no shared rows and keeps the order of the rows.

#include <algorithm>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <ffclib/coloring.hpp>

#include "common.hpp"

namespace {

using test::expect;

// Row sets as offset and row arrays.
struct Rows {
    std::vector<int> offset{0}, row;
    void add(const std::vector<int>& rows) {
        row.insert(row.end(), rows.begin(), rows.end());
        offset.push_back(static_cast<int>(row.size()));
    }
};

void testByHand() {
    Rows clique;
    for (int c = 0; c < 4; ++c) clique.add({0, c + 1});
    ffclib::Coloring coloring = ffclib::colorContacts(clique.offset, clique.row, 5);
    expect(coloring.colors() == 4 && coloring.maxMultiplicity == 4, "clique: one color per contact");

    Rows path;  // contact c on rows c and c + 1
    for (int c = 0; c < 4; ++c) path.add({c, c + 1});
    coloring = ffclib::colorContacts(path.offset, path.row, 5);
    expect(coloring.colors() == 2 && coloring.order == std::vector<int>{0, 2, 1, 3} && coloring.start == std::vector<int>{0, 2, 4} && coloring.maxMultiplicity == 2, "path: two colors");

    Rows disjoint;
    for (int c = 0; c < 5; ++c) disjoint.add({2 * c, 2 * c + 1});
    coloring = ffclib::colorContacts(disjoint.offset, disjoint.row, 10);
    expect(coloring.colors() == 1 && coloring.start == std::vector<int>{0, 5} && coloring.maxMultiplicity == 1, "disjoint contacts: one color");

    Rows empty;
    empty.add({});
    empty.add({0});
    empty.add({});
    empty.add({0});
    coloring = ffclib::colorContacts(empty.offset, empty.row, 1);
    expect(coloring.colors() == 2 && coloring.order == std::vector<int>{0, 1, 2, 3} && coloring.start == std::vector<int>{0, 3, 4}, "contacts without rows get color 0");

    coloring = ffclib::colorContacts(std::vector<int>{0}, {}, 0);
    expect(coloring.colors() == 0 && coloring.order.empty() && coloring.maxMultiplicity == 0, "no contacts, no colors");
}

void testRandom() {
    std::mt19937 gen(5);
    const int nc = 300, rows = 200;
    std::uniform_int_distribution<int> count(1, 12), anyRow(0, rows - 1);
    Rows sets;
    for (int c = 0; c < nc; ++c) {
        std::set<int> s;
        for (int k = count(gen); k > 0; --k) s.insert(anyRow(gen));
        sets.add(std::vector<int>(s.begin(), s.end()));
    }
    const ffclib::Coloring coloring = ffclib::colorContacts(sets.offset, sets.row, rows);

    std::vector<int> sorted = coloring.order;
    std::sort(sorted.begin(), sorted.end());
    bool permutation = static_cast<int>(sorted.size()) == nc;
    for (int c = 0; permutation && c < nc; ++c) permutation = sorted[c] == c;
    expect(permutation && coloring.start.front() == 0 && coloring.start.back() == nc, "random: the order is a permutation of the contacts");

    std::vector<int> color(nc);
    bool ascending = true, disjoint = true;
    for (int k = 0; k < coloring.colors(); ++k) {
        std::vector<char> used(rows, 0);
        for (int i = coloring.start[k]; i < coloring.start[k + 1]; ++i) {
            const int c = coloring.order[i];
            color[c] = k;
            if (i > coloring.start[k] && coloring.order[i - 1] >= c) ascending = false;
            for (int p = sets.offset[c]; p < sets.offset[c + 1]; ++p) {
                if (used[sets.row[p]]) disjoint = false;
                used[sets.row[p]] = 1;
            }
        }
    }
    expect(ascending, "random: contacts ascending within a color");
    expect(disjoint, "random: contacts of one color have disjoint rows");

    auto share = [&](int c, int d) {
        for (int p = sets.offset[c]; p < sets.offset[c + 1]; ++p)
            for (int q = sets.offset[d]; q < sets.offset[d + 1]; ++q)
                if (sets.row[p] == sets.row[q]) return true;
        return false;
    };
    bool firstFit = true;
    for (int c = 0; c < nc; ++c)
        for (int k = 0; k < color[c]; ++k) {
            bool conflict = false;
            for (int i = coloring.start[k]; !conflict && i < coloring.start[k + 1]; ++i) conflict = share(c, coloring.order[i]);
            if (!conflict) firstFit = false;
        }
    expect(firstFit, "random: a contact of color k shares a row with a contact of each color below k");

    std::vector<int> multiplicity(rows, 0);
    for (const int j : sets.row) ++multiplicity[j];
    const int maxMultiplicity = *std::max_element(multiplicity.begin(), multiplicity.end());
    expect(coloring.maxMultiplicity == maxMultiplicity && coloring.colors() >= maxMultiplicity, "random: the multiplicity is the largest number of contacts on a row, a lower bound of the colors");
}

// Random row sets: rows 0..9 are shared by many contacts (like the root of an elimination tree), the others by few.
Rows randomSets(int nc, int rows, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> count(1, 8), anyRow(10, rows - 1), rootRow(0, 9);
    Rows sets;
    for (int c = 0; c < nc; ++c) {
        std::set<int> s;
        for (int k = count(gen); k > 0; --k) s.insert(anyRow(gen));
        s.insert(rootRow(gen));
        sets.add(std::vector<int>(s.begin(), s.end()));
    }
    return sets;
}

void testRelaxed() {
    const int nc = 300, rows = 400;
    const Rows sets = randomSets(nc, rows, 11);
    const ffclib::Coloring exact = ffclib::colorContacts(sets.offset, sets.row, rows);
    const ffclib::Coloring same = ffclib::colorContacts(sets.offset, sets.row, rows, exact.maxMultiplicity);
    expect(same.order == exact.order && same.start == exact.start && same.interfaceRows == 0, "relaxed: an interface at the largest multiplicity gives the exact coloring");

    const int interface = 6;
    const ffclib::Coloring relaxed = ffclib::colorContacts(sets.offset, sets.row, rows, interface);
    std::vector<int> multiplicity(rows, 0);
    for (const int j : sets.row) ++multiplicity[j];
    int interfaceRows = 0;
    for (const int m : multiplicity) interfaceRows += m > interface;
    bool onlyInterface = true;
    for (int k = 0; k < relaxed.colors(); ++k) {
        std::vector<char> used(rows, 0);
        for (int i = relaxed.start[k]; i < relaxed.start[k + 1]; ++i)
            for (int p = sets.offset[relaxed.order[i]]; p < sets.offset[relaxed.order[i] + 1]; ++p) {
                if (used[sets.row[p]] && multiplicity[sets.row[p]] <= interface) onlyInterface = false;
                used[sets.row[p]] = 1;
            }
    }
    expect(onlyInterface && relaxed.interfaceRows == interfaceRows && interfaceRows > 0, "relaxed: contacts of a color share only interface rows");
    expect(relaxed.colors() < exact.colors(), "relaxed: fewer colors than the exact coloring");
}

// The properties of groupLayout() for the given groups (item 4); `exact`: the groups have disjoint rows.
void checkLayout(const Rows& sets, int rows, const std::vector<int>& order, const std::vector<int>& start, bool exact, const std::string& name) {
    const ffclib::GroupLayout layout = ffclib::groupLayout(sets.offset, sets.row, rows, order, start);
    const int nc = static_cast<int>(order.size());
    bool ok = layout.offset.size() == order.size() + 1 && layout.row.size() == sets.row.size() && layout.source.size() == sets.row.size() && layout.groups() == static_cast<int>(start.size()) - 1;
    std::vector<int> seenPosition(sets.row.size(), 0), hits(layout.row.size(), 0);
    for (int k = 0; ok && k < nc; ++k) {
        const int c = order[k];
        ok = layout.offset[k + 1] - layout.offset[k] == sets.offset[c + 1] - sets.offset[c] && layout.offset[k] <= layout.split[k] && layout.split[k] <= layout.offset[k + 1];
        for (int p = layout.offset[k]; ok && p < layout.offset[k + 1]; ++p) {
            const int source = layout.source[p];
            ok = source >= sets.offset[c] && source < sets.offset[c + 1] && sets.row[source] == layout.row[p] && ++seenPosition[source] == 1;
        }
    }
    expect(ok, "layout, " + name + ": positions are the contacts' rows in group order");

    bool exclusive = true, shared = true, ordered = true;
    for (int g = 0; g < layout.groups(); ++g) {
        std::vector<int> count(rows, 0);
        for (int k = start[g]; k < start[g + 1]; ++k)
            for (int p = layout.offset[k]; p < layout.offset[k + 1]; ++p) ++count[layout.row[p]];
        for (int k = start[g]; k < start[g + 1]; ++k)
            for (int p = layout.offset[k]; p < layout.offset[k + 1]; ++p) {
                if ((p < layout.split[k]) != (count[layout.row[p]] == 1)) exclusive = false;
                if (p > layout.offset[k] && p != layout.split[k] && layout.source[p] < layout.source[p - 1]) ordered = false;
            }
        for (int i = layout.sharedStart[g]; i < layout.sharedStart[g + 1]; ++i) {
            if (i > layout.sharedStart[g] && layout.sharedRow[i] <= layout.sharedRow[i - 1]) shared = false;
            for (int e = layout.sharedEntryStart[i]; e < layout.sharedEntryStart[i + 1]; ++e) {
                const int p = layout.sharedPosition[e], k = layout.sharedContact[e];
                if (k < start[g] || k >= start[g + 1] || p < layout.split[k] || p >= layout.offset[k + 1] || layout.row[p] != layout.sharedRow[i] || ++hits[p] != 1) shared = false;
                if (e > layout.sharedEntryStart[i] && layout.sharedContact[e - 1] >= k) shared = false;
            }
        }
    }
    for (int k = 0; k < nc; ++k)
        for (int p = layout.split[k]; p < layout.offset[k + 1]; ++p)
            if (hits[p] != 1) shared = false;
    expect(exclusive, "layout, " + name + ": exclusive rows first, each touched by one contact of its group");
    expect(shared, "layout, " + name + ": the shared rows list each shared position once, in contact order");
    expect(ordered, "layout, " + name + ": each part keeps the order of the rows");
    if (exact)
        expect(
            layout.sharedRow.empty() && layout.source ==
                                            [&] {
                                                std::vector<int> source;
                                                for (const int c : order)
                                                    for (int p = sets.offset[c]; p < sets.offset[c + 1]; ++p) source.push_back(p);
                                                return source;
                                            }(),
            "layout, " + name + ": an exact coloring shares no rows and keeps the order");
}

void testLayout() {
    const int nc = 300, rows = 400;
    const Rows sets = randomSets(nc, rows, 17);
    const ffclib::Coloring exact = ffclib::colorContacts(sets.offset, sets.row, rows);
    checkLayout(sets, rows, exact.order, exact.start, true, "exact coloring");
    const ffclib::Coloring relaxed = ffclib::colorContacts(sets.offset, sets.row, rows, 6);
    checkLayout(sets, rows, relaxed.order, relaxed.start, false, "relaxed coloring");
    std::vector<int> identity(nc);
    for (int c = 0; c < nc; ++c) identity[c] = c;
    checkLayout(sets, rows, identity, {0, nc}, false, "one group");
}

}  // namespace

int main() {
    testByHand();
    testRandom();
    testRelaxed();
    testLayout();
    return test::finish("test_coloring");
}
