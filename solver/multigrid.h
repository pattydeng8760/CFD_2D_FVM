#ifndef CFD_MULTIGRID_H
#define CFD_MULTIGRID_H
#include "operators.h"
#include <memory>
#include <vector>

namespace fv {
/// @brief Distributed pressure V-cycle. Each aggregate belongs to a single rank.
class Multigrid {
    const Block& b;
    const Stencil& a;
    Field work,pivot;
    std::vector<int> x,y;
    std::unique_ptr<Block> coarse;
    std::unique_ptr<Stencil> matrix;
    std::unique_ptr<Multigrid> child;
    Field load,correction;

    /// @brief Solve vertical line blocks with a damped simultaneous update.
    /// @param rhs,x Local integrated residual and correction (nx+2,ny+2).
    void smooth(const Field& rhs,Field& x);
public:
    /// @param block,stencil Owned pressure operator on the current grid.
    /// @param sx,sy Local counts to the step corner, clamped to block extents.
    Multigrid(const Block& block,const Stencil& stencil,int sx,int sy);
    /// @param rhs Local integrated mass defect per unit depth, including halos.
    /// @param result Output pressure correction [Pa] including one ghost layer.
    void apply(const Field& rhs,Field& result);
};
}
#endif
