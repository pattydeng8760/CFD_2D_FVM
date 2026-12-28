#ifndef CFD_BLOCKS_H
#define CFD_BLOCKS_H
#include <mpi.h>
#include <rarray>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

using Field = rarray<double,2>;

/// @brief Nonperiodic Cartesian partition. Local owned indices start at (1,1).
struct Block {
    MPI_Comm comm;
    int rank, nx, ny, i0, j0, west, east, south, north;
    MPI_Datatype line;
    /// @param nx_global,ny_global Global cell counts. bx and by specify the rank grid.
    Block(int nx_global, int ny_global, int bx, int by);
    /// @brief Keep the same Cartesian neighbors on a rank-local coarse grid.
    /// @param parent Fine partition. nx_local,ny_local count owned aggregates.
    Block(const Block& parent,int nx_local,int ny_local);
    ~Block();
    Block(const Block&) = delete;
    /// @return Cell array (nx+2, ny+2) with one ghost layer.
    Field field() const;
    /// @param q Local scalar (nx+2,ny+2). Updates internal ghosts in place.
    void exchange(Field& q) const;
    /// @param value One local scalar. @return Global sum over all blocks.
    double sum(double value) const;
};
#endif
