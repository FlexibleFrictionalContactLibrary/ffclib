#include <ffclib/ordering.hpp>

#include <algorithm>
#include <numeric>
#include <stdexcept>

#include <Eigen/OrderingMethods>

#ifdef FFCLIB_WITH_METIS
#include <metis.h>
#endif

namespace ffclib {

namespace {

// Parts of at most this many vertices are not dissected further but ordered by AMD. Between 8 and 64 the paths hardly
// change (slinky: 105-109 rows per contact); larger leaves lengthen them (128: 135, 256: 201).
constexpr int kLeafSize = 32;

// The graph of a symmetric pattern in compressed rows: the neighbors of vertex i are adjacency[start[i] .. start[i + 1]),
// ascending, without i itself.
struct Graph {
    std::vector<int> start, adjacency;
    int size() const { return static_cast<int>(start.size()) - 1; }
};

// The graph of A: i != j are adjacent if A_ij or A_ji is an entry.
Graph adjacencyGraph(const CSC& A) {
    const int n = static_cast<int>(A.cols());
    std::vector<std::vector<int>> neighbors(n);
    for (int j = 0; j < n; ++j)
        for (CSC::InnerIterator it(A, j); it; ++it) {
            const int i = static_cast<int>(it.row());
            if (i == j) continue;
            neighbors[i].push_back(j);
            neighbors[j].push_back(i);
        }
    Graph graph;
    graph.start.assign(n + 1, 0);
    for (int i = 0; i < n; ++i) {
        std::sort(neighbors[i].begin(), neighbors[i].end());
        neighbors[i].erase(std::unique(neighbors[i].begin(), neighbors[i].end()), neighbors[i].end());
        graph.adjacency.insert(graph.adjacency.end(), neighbors[i].begin(), neighbors[i].end());
        graph.start[i + 1] = static_cast<int>(graph.adjacency.size());
    }
    return graph;
}

// 0, 1, ..., n - 1.
std::vector<int> allVertices(int n) {
    std::vector<int> vertices(n);
    std::iota(vertices.begin(), vertices.end(), 0);
    return vertices;
}

// The pattern (with diagonal, both triangles) of the subgraph induced by the vertices `part`, vertex part[i] as row i.
// `local` is a workspace of the graph's size, -1 everywhere before and after.
CSC inducedPattern(const std::vector<int>& part, const Graph& graph, std::vector<int>& local) {
    const int m = static_cast<int>(part.size());
    for (int i = 0; i < m; ++i) local[part[i]] = i;
    std::vector<Eigen::Triplet<double>> t;
    for (int i = 0; i < m; ++i) {
        t.emplace_back(i, i, 1.0);
        for (int p = graph.start[part[i]]; p < graph.start[part[i] + 1]; ++p)
            if (local[graph.adjacency[p]] >= 0) t.emplace_back(local[graph.adjacency[p]], i, 1.0);
    }
    for (const int v : part) local[v] = -1;
    CSC A(m, m);
    A.setFromTriplets(t.begin(), t.end());
    return A;
}

// AMD order of the vertices `part` (of their induced subgraph); `local` as in inducedPattern().
std::vector<int> amdOrder(const std::vector<int>& part, const Graph& graph, std::vector<int>& local) {
    Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int> perm;
    Eigen::AMDOrdering<int>()(inducedPattern(part, graph, local), perm);  // perm.indices()[k]: the row eliminated k-th
    std::vector<int> order(part.size());
    for (std::size_t k = 0; k < order.size(); ++k) order[k] = part[perm.indices()[static_cast<Eigen::Index>(k)]];
    return order;
}

class NestedDissection {
   public:
    explicit NestedDissection(const Graph& graph) : m_graph(graph), m_part(graph.size(), -1), m_level(graph.size(), -1), m_local(graph.size(), -1) { m_order.reserve(graph.size()); }

    std::vector<int> order() {
        std::vector<int> all = allVertices(m_graph.size());
        dissect(all);
        return std::move(m_order);
    }

   private:
    // The breadth-first levels of a connected part from a root: the vertices in visiting order and where each level
    // starts among them (one entry per level, plus the end).
    struct Levels {
        std::vector<int> visited, start;
        int count() const { return static_cast<int>(start.size()) - 1; }
    };

    // A part split by a separator: no edge joins `lower` and `upper`.
    struct Bisection {
        std::vector<int> lower, upper, separator;
    };

    // Orders the vertices of `part`: connected components one by one, a connected part by a level separator after
    // both halves, small parts by AMD.
    void dissect(std::vector<int>& part) {
        if (part.empty()) return;
        const int id = enter(part);
        if (static_cast<int>(part.size()) <= kLeafSize) {
            appendAmdOrder(part);
            return;
        }
        std::vector<std::vector<int>> parts = components(part, id);
        if (parts.size() > 1) {
            for (auto& component : parts) dissect(component);
            return;
        }
        const Levels levels = pseudoPeripheralLevels(part, id);
        if (levels.count() < 3) {  // no level separates two nonempty parts
            clearLevels(levels);
            appendAmdOrder(part);
            return;
        }
        Bisection halves = bisect(levels, id);
        clearLevels(levels);
        std::vector<int>().swap(part);  // frees it: not needed during the recursion
        dissect(halves.lower);
        dissect(halves.upper);
        appendAmdOrder(halves.separator);
    }

    // Marks the vertices of `part` as the part with a new id, which restricts the searches to them.
    int enter(const std::vector<int>& part) {
        const int id = m_nextId++;
        for (const int v : part) m_part[v] = id;
        return id;
    }

    // Appends the AMD order of `part` to the order and removes its vertices from the graph that is still dissected.
    void appendAmdOrder(const std::vector<int>& part) {
        for (const int v : part) m_part[v] = -1;
        const std::vector<int> order = amdOrder(part, m_graph, m_local);
        m_order.insert(m_order.end(), order.begin(), order.end());
    }

    // The connected components of the part `id`, the first one containing part.front().
    std::vector<std::vector<int>> components(const std::vector<int>& part, int id) {
        std::vector<Levels> found{levelsFrom(part.front(), id)};
        for (const int v : part)
            if (m_level[v] < 0) found.push_back(levelsFrom(v, id));  // the levels found so far stay set: their vertices are skipped
        std::vector<std::vector<int>> parts;
        for (Levels& levels : found) {
            clearLevels(levels);
            parts.push_back(std::move(levels.visited));
        }
        return parts;
    }

    // The levels from a pseudo-peripheral root of the connected part `id`: start at a vertex of minimum degree, and move
    // to a vertex of minimum degree in the last level while the number of levels grows. Leaves m_level set for them.
    Levels pseudoPeripheralLevels(const std::vector<int>& part, int id) {
        int root = minimumDegreeVertex(part.begin(), part.end(), id);
        Levels levels = levelsFrom(root, id);
        for (;;) {
            const auto visited = levels.visited.begin();
            const int candidate = minimumDegreeVertex(visited + levels.start[levels.count() - 1], visited + levels.start[levels.count()], id);
            clearLevels(levels);
            Levels next = levelsFrom(candidate, id);
            if (next.count() <= levels.count()) {
                clearLevels(next);
                return levelsFrom(root, id);
            }
            root = candidate;
            levels = std::move(next);
        }
    }

    // The separator: the level that splits the part most evenly (not the first or last), restricted to its vertices
    // with a neighbor in the next level; its other vertices join the lower half. Needs m_level set for `levels`.
    Bisection bisect(const Levels& levels, int id) const {
        const int s = separatorLevel(levels);
        const auto& visited = levels.visited;
        Bisection halves;
        halves.lower.assign(visited.begin(), visited.begin() + levels.start[s]);
        halves.upper.assign(visited.begin() + levels.start[s + 1], visited.end());
        for (int k = levels.start[s]; k < levels.start[s + 1]; ++k) (hasNeighborInLevel(visited[k], s + 1, id) ? halves.separator : halves.lower).push_back(visited[k]);
        return halves;
    }

    // The level s in [1, count - 2] with the most equal numbers of vertices before and after it.
    static int separatorLevel(const Levels& levels) {
        const int n = static_cast<int>(levels.visited.size());
        auto imbalance = [&](int l) { return std::abs(levels.start[l] - (n - levels.start[l + 1])); };
        int s = 1;
        for (int l = 2; l <= levels.count() - 2; ++l)
            if (imbalance(l) < imbalance(s)) s = l;
        return s;
    }

    // The breadth-first levels of the part `id` from `root`. Sets m_level for the visited vertices (clearLevels()).
    Levels levelsFrom(int root, int id) {
        Levels levels;
        levels.visited.push_back(root);
        levels.start.push_back(0);
        m_level[root] = 0;
        std::size_t begin = 0;
        while (begin < levels.visited.size()) {
            const std::size_t end = levels.visited.size();
            for (std::size_t k = begin; k < end; ++k) {
                const int v = levels.visited[k];
                for (int p = m_graph.start[v]; p < m_graph.start[v + 1]; ++p) {
                    const int w = m_graph.adjacency[p];
                    if (m_part[w] == id && m_level[w] < 0) {
                        m_level[w] = m_level[v] + 1;
                        levels.visited.push_back(w);
                    }
                }
            }
            levels.start.push_back(static_cast<int>(end));
            begin = end;
        }
        return levels;
    }

    void clearLevels(const Levels& levels) {
        for (const int v : levels.visited) m_level[v] = -1;
    }

    // The first vertex of [first, last) with the fewest neighbors in the part `id`.
    template <typename Iterator>
    int minimumDegreeVertex(Iterator first, Iterator last, int id) const {
        int best = *first, bestDegree = degree(best, id);
        for (Iterator it = first; it != last; ++it)
            if (degree(*it, id) < bestDegree) best = *it, bestDegree = degree(*it, id);
        return best;
    }

    int degree(int v, int id) const {
        int d = 0;
        for (int p = m_graph.start[v]; p < m_graph.start[v + 1]; ++p) d += m_part[m_graph.adjacency[p]] == id;
        return d;
    }

    bool hasNeighborInLevel(int v, int level, int id) const {
        for (int p = m_graph.start[v]; p < m_graph.start[v + 1]; ++p)
            if (m_part[m_graph.adjacency[p]] == id && m_level[m_graph.adjacency[p]] == level) return true;
        return false;
    }

    const Graph& m_graph;
    std::vector<int> m_part;   // id of the part being dissected that contains each vertex, -1 once ordered
    std::vector<int> m_level;  // breadth-first level, -1 outside the current search
    std::vector<int> m_local;  // workspace of inducedPattern()
    std::vector<int> m_order;
    int m_nextId{0};
};

#ifdef FFCLIB_WITH_METIS
// METIS's idx_t is 32 or 64 bits wide, as METIS was built.
std::vector<int> metisOrder(const Graph& graph) {
    idx_t n = graph.size();
    if (n == 0) return {};
    std::vector<idx_t> xadj(graph.start.begin(), graph.start.end()), adjacency(graph.adjacency.begin(), graph.adjacency.end()), perm(n), iperm(n);
    if (METIS_NodeND(&n, xadj.data(), adjacency.data(), nullptr, nullptr, perm.data(), iperm.data()) != METIS_OK) throw std::runtime_error("ffclib ordering: METIS_NodeND failed");
    return std::vector<int>(perm.begin(), perm.end());  // perm[k]: the row of A eliminated k-th
}
#else
std::vector<int> metisOrder(const Graph& /*graph*/) {
    throw std::invalid_argument("ffclib ordering: built without METIS (FFCLIB_WITH_METIS)");
}
#endif

}  // namespace

std::vector<int> eliminationOrder(const CSC& A, Ordering ordering) {
    const Graph graph = adjacencyGraph(A);
    switch (ordering) {
        case Ordering::AMD: {
            std::vector<int> local(graph.size(), -1);
            return amdOrder(allVertices(graph.size()), graph, local);
        }
        case Ordering::NestedDissection:
            return NestedDissection(graph).order();
        case Ordering::METIS:
            return metisOrder(graph);
    }
    throw std::invalid_argument("ffclib ordering: unknown ordering");
}

}  // namespace ffclib
