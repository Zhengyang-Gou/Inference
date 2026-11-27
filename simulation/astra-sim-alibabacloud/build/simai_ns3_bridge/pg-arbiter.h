#ifndef SIMAI_NS3_PG_ARBITER_H
#define SIMAI_NS3_PG_ARBITER_H

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

namespace ns3 {

// One hardware port. The owner supplies only the next wire size of each
// eligible PG. Queue zero (control) bypasses this data-PG arbiter.
class PgArbiter {
public:
    static constexpr uint32_t kCount = 8;
    using Quanta = std::array<uint64_t, kCount>;

    void Configure(bool dwrr, const Quanta& quanta)
    {
        m_dwrr = dwrr;
        m_quantum = quanta;
        m_deficit.fill(0);
        m_pg = 1;
        m_inVisit = false;
    }

    void ResetCredit(uint32_t pg) { m_deficit[pg] = 0; }

    template <typename HeadSize>
    uint32_t Select(HeadSize headSize)
    {
        if (!m_dwrr) {
            for (uint32_t pg = 1; pg < kCount; ++pg) {
                if (headSize(pg) != 0)
                    return pg;
            }
            return kCount;
        }

        std::array<uint32_t, kCount> bytes{};
        bool ready = false;
        for (uint32_t pg = 1; pg < kCount; ++pg) {
            bytes[pg] = headSize(pg);
            ready |= bytes[pg] != 0;
            if (bytes[pg] == 0)
                ResetCredit(pg);
        }
        if (!ready)
            return kCount;

        if (m_inVisit) {
            if (bytes[m_pg] != 0 && bytes[m_pg] <= m_deficit[m_pg]) {
                m_deficit[m_pg] -= bytes[m_pg];
                return m_pg;
            }
            NextPg();
        }
        for (;;) {
            for (uint32_t visited = 1; visited < kCount; ++visited) {
                if (bytes[m_pg] != 0) {
                    m_deficit[m_pg] += m_quantum[m_pg];
                    if (bytes[m_pg] <= m_deficit[m_pg]) {
                        m_deficit[m_pg] -= bytes[m_pg];
                        m_inVisit = true;
                        return m_pg;
                    }
                }
                NextPg();
            }

            // A full visit to every PG could not pay for any head. Skip the
            // remaining full rounds in which no head would become sendable.
            uint64_t rounds = std::numeric_limits<uint64_t>::max();
            for (uint32_t pg = 1; pg < kCount; ++pg) {
                if (bytes[pg] != 0)
                    rounds = std::min(rounds, (bytes[pg] - m_deficit[pg] - 1) / m_quantum[pg]);
            }
            for (uint32_t pg = 1; pg < kCount; ++pg) {
                if (bytes[pg] != 0)
                    m_deficit[pg] += rounds * m_quantum[pg];
            }
        }
    }

private:
    void NextPg()
    {
        m_pg = m_pg + 1 == kCount ? 1 : m_pg + 1;
        m_inVisit = false;
    }

    bool m_dwrr = false;
    Quanta m_quantum{};
    Quanta m_deficit{};
    uint32_t m_pg = 1;
    bool m_inVisit = false;
};

} // namespace ns3

#endif
