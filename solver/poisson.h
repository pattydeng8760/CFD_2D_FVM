#ifndef CFD_POISSON_H
#define CFD_POISSON_H

#include "blocks.h"
#include <complex>
#include <vector>

/// @brief Distribute complete coordinate lines among the ranks of one Cartesian strip.
class CosineLines {
    using Complex = std::complex<double>;
    MPI_Comm strip;
    int length, lines, processes, rank, owned;
    std::vector<int> send,receive,offset,position;
    std::vector<double> packed, full;
    std::vector<Complex> roots, phase, input, output;

    /// @brief Evaluate a mixed-radix Fourier sum using precomputed roots.
    /// @param src Strided complex input. dst contains count contiguous outputs.
    /// @param count,stride Current transform length and input stride.
    void fft(const Complex* src, Complex* dst, int count, int stride);
public:
    /// @param b Cartesian process topology.
    /// @param axis Coordinate to transform (0 for x and 1 for y).
    /// @param cells Global length in cells along that direction.
    CosineLines(const Block& b, int axis, int cells);
    ~CosineLines();
    CosineLines(const CosineLines&) = delete;

    /// @brief Transform local block in place with a cell-centered cosine basis.
    /// @param data Local (nx*ny,) cell values without halos, y varies fastest.
    /// @param axis Direction matching this strip.
    /// @param inverse Use the inverse cosine transform when true.
    void transform(std::vector<double>& data, int axis, bool inverse);
};

/// @brief Apply a uniform Neumann Laplacian inverse on the mean-free subspace.
class Poisson {
    const Block& b;
    CosineLines x,y;
    std::vector<double> values,inverse;
public:
    /// @param block Local Cartesian partition.
    /// @param nx,ny Global grid dimensions.
    /// @param dx,dy Uniform cell spacings [m].
    Poisson(const Block& block,int nx,int ny,double dx,double dy);
    /// @param r Input cell residual (nx+2,ny+2).
    /// @param z Output preconditioned residual of the same shape.
    void apply(const Field& r,Field& z);
};
#endif
