#include <ffclib/coloring.hpp>

#include <algorithm>
#include <numeric>

namespace ffclib {

Coloring colorContacts(const std::vector<int>& offset, const std::vector<int>& row, int rows, int interface) {
    const int nc = static_cast<int>(offset.size()) - 1;
    Coloring coloring;
    std::vector<int> multiplicity(static_cast<std::size_t>(rows), 0);
    for (const int j : row) coloring.maxMultiplicity = std::max(coloring.maxMultiplicity, ++multiplicity[j]);
    for (const int m : multiplicity) coloring.interfaceRows += m > interface;
    auto counted = [&](int j) { return multiplicity[j] <= interface; };

    auto rowCount = [&](int c) { return offset[c + 1] - offset[c]; };
    std::vector<int> byRows(static_cast<std::size_t>(nc));
    std::iota(byRows.begin(), byRows.end(), 0);
    std::stable_sort(byRows.begin(), byRows.end(), [&](int a, int b) { return rowCount(a) > rowCount(b); });

    // The colors already used at each row, as one linked list per row in flat arrays: head[j] is the first entry of
    // row j (-1: none), next[e] the entry after e, used[e] its color.
    std::vector<int> head(static_cast<std::size_t>(rows), -1), next, used;
    next.reserve(row.size());
    used.reserve(row.size());
    std::vector<int> color(static_cast<std::size_t>(nc));
    std::vector<int> taken;  // taken[k] == c: color k is used by a contact sharing a row with c
    int colors = nc > 0 ? 1 : 0;
    taken.assign(static_cast<std::size_t>(colors), -1);
    for (const int c : byRows) {
        // The colors of the contacts sharing a row with c. The scan stops once all colors are taken (c gets a new one).
        // It runs from the last row of c down: rows with large indices are shared by many contacts in the blocks Y_c
        // (the rows near the root of the elimination tree), so the stop comes early on one flexible body.
        int takenCount = 0;
        for (int p = offset[c + 1] - 1; p >= offset[c] && takenCount < colors; --p)
            if (counted(row[p]))
                for (int e = head[row[p]]; e != -1 && takenCount < colors; e = next[e])
                    if (taken[used[e]] != c) {
                        taken[used[e]] = c;
                        ++takenCount;
                    }
        int k = 0;
        while (k < colors && taken[k] == c) ++k;
        if (k == colors) {
            ++colors;
            taken.push_back(-1);
        }
        color[c] = k;
        for (int p = offset[c]; p < offset[c + 1]; ++p) {
            if (!counted(row[p])) continue;
            used.push_back(k);
            next.push_back(head[row[p]]);
            head[row[p]] = static_cast<int>(used.size()) - 1;
        }
    }

    // Counting sort by color, ascending contacts within a color.
    coloring.start.assign(static_cast<std::size_t>(colors) + 1, 0);
    for (int c = 0; c < nc; ++c) ++coloring.start[color[c] + 1];
    std::partial_sum(coloring.start.begin(), coloring.start.end(), coloring.start.begin());
    coloring.order.resize(static_cast<std::size_t>(nc));
    std::vector<int> fill(coloring.start.begin(), coloring.start.end() - 1);
    for (int c = 0; c < nc; ++c) coloring.order[fill[color[c]]++] = c;
    return coloring;
}

GroupLayout groupLayout(const std::vector<int>& offset, const std::vector<int>& row, int rows, const std::vector<int>& order, const std::vector<int>& start) {
    GroupLayout layout;
    layout.order = order;
    layout.start = start;
    const int nc = static_cast<int>(order.size());
    layout.offset.assign(1, 0);
    layout.offset.reserve(static_cast<std::size_t>(nc) + 1);
    layout.split.resize(static_cast<std::size_t>(nc));
    layout.row.reserve(row.size());
    layout.source.reserve(row.size());
    layout.sharedStart.assign(1, 0);
    layout.sharedEntryStart.assign(1, 0);
    std::vector<int> count(static_cast<std::size_t>(rows), 0), local(static_cast<std::size_t>(rows), -1), fill;
    for (int g = 0; g + 1 < static_cast<int>(start.size()); ++g) {
        for (int k = start[g]; k < start[g + 1]; ++k)
            for (int p = offset[order[k]]; p < offset[order[k] + 1]; ++p) ++count[row[p]];
        for (int k = start[g]; k < start[g + 1]; ++k) {
            const int c = order[k];
            for (const bool exclusive : {true, false}) {
                for (int p = offset[c]; p < offset[c + 1]; ++p)
                    if ((count[row[p]] == 1) == exclusive) {
                        layout.row.push_back(row[p]);
                        layout.source.push_back(p);
                    }
                if (exclusive) layout.split[k] = static_cast<int>(layout.row.size());
            }
            layout.offset.push_back(static_cast<int>(layout.row.size()));
        }
        // The shared rows of the group, ascending, with their entries in the order of the contacts.
        const int first = static_cast<int>(layout.sharedRow.size());
        for (int k = start[g]; k < start[g + 1]; ++k)
            for (int p = layout.split[k]; p < layout.offset[k + 1]; ++p)
                if (local[layout.row[p]] < 0) {
                    local[layout.row[p]] = 0;
                    layout.sharedRow.push_back(layout.row[p]);
                }
        std::sort(layout.sharedRow.begin() + first, layout.sharedRow.end());
        fill.clear();
        for (int i = first; i < static_cast<int>(layout.sharedRow.size()); ++i) {
            local[layout.sharedRow[i]] = i - first;
            fill.push_back(layout.sharedEntryStart.back());
            layout.sharedEntryStart.push_back(layout.sharedEntryStart.back() + count[layout.sharedRow[i]]);
        }
        layout.sharedPosition.resize(static_cast<std::size_t>(layout.sharedEntryStart.back()));
        layout.sharedContact.resize(static_cast<std::size_t>(layout.sharedEntryStart.back()));
        for (int k = start[g]; k < start[g + 1]; ++k)
            for (int p = layout.split[k]; p < layout.offset[k + 1]; ++p) {
                const int e = fill[local[layout.row[p]]]++;
                layout.sharedPosition[e] = p;
                layout.sharedContact[e] = k;
            }
        layout.sharedStart.push_back(static_cast<int>(layout.sharedRow.size()));
        for (int k = start[g]; k < start[g + 1]; ++k)
            for (int p = offset[order[k]]; p < offset[order[k] + 1]; ++p) {
                count[row[p]] = 0;
                local[row[p]] = -1;
            }
    }
    return layout;
}

}  // namespace ffclib
