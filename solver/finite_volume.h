#ifndef FINITE_VOLUME_H
#define FINITE_VOLUME_H
#include "blocks.h"
#include <vector>

/// @brief Case data validated by pre/case.py. SI units per unit depth.
struct Case {
    enum PressureMethod { Jacobi, Cosine, Multigrid };
    int nx,ny,bx,by;
    double dx,dy,rho,mu,p0,west,east,south,north;
    double alpha,beta,tol,pressure_tol;
    int max_iter,sweeps,max_cg,interval,convection,preconditioner;
    int simplec=0,steps=0,correctors=2,max_outer=20,save_interval=1;
    double dt=0.,cfl_limit=1.,inner_tol=1e-9;
    std::string method;
    bool adaptive=false,coarse_grid=false;
    double pseudo_cfl=0.,pseudo_max=0.;
    int startup=0;  // Maximum coarse SIMPLE sweeps, zero disables initialization
    int sx=0,sy=0;  // Solid step dimensions in global cells
    double inlet=0.,outlet=0.;
    double slip_w=0.,slip_e=0.,slip_s=0.,slip_n=0.;  // Physical slip lengths [m]

    /// @param length Navier length [m], infinity for zero tangential traction.
    /// @param spacing Normal cell spacing [m] on this grid level.
    /// @return Fraction of the half-cell Dirichlet conductance retained.
    static double tangential(double length,double spacing) {
        return spacing/(spacing+2*length);
    }

    std::vector<unsigned char> mask;  // Global [x,y] bytes for a fixed image obstacle

    /// @return True inside the solid, using one-based global cell indices.
    bool solid(int x,int y) const {
        if(mask.empty()) return x<=sx && y<=sy && x>0 && y>0;
        return x>0 && y>0 && x<=nx && y<=ny && mask[(x-1)*ny+y-1];
    }

    /// @return True for an interior fluid face in the given Cartesian direction.
    bool open_x(int x,int y) const {
        return x<nx && !solid(x,y) && !solid(x+1,y);
    }
    /// @return True for an interior fluid face normal to y.
    bool open_y(int x,int y) const {
        return y<ny && !solid(x,y) && !solid(x,y+1);
    }
};

/// @brief Owned cell fields plus one layer of neighboring values.
struct Flow {
    Field u,v,p,fx,fy;
    /// @param b MPI block. Face arrays store east and north flows at [i][j].
    explicit Flow(const Block& b);
};

/// @brief Solve steady incompressible momentum and continuity by SIMPLE.
/// @param b Local ownership and Cartesian communicator.
/// @param c Physical properties and numerical controls.
/// @param f Local u, v, p and mass flux arrays (nx+2,ny+2), updated in place.
/// @return True if all global equation defects meet tolerance.
bool solve(const Block& b, const Case& c, Flow& f);

/// @brief Export local cell fields and conservative divergence after the final sweep.
/// @param b Local block offsets and extents.
/// @param c Uniform cell sizes and density.
/// @param f Local field arrays (nx+2, ny+2).
void save_block(const Block& b, const Case& c, const Flow& f, const std::string& prefix="");
#endif
