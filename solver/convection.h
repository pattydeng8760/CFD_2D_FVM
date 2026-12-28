#ifndef CFD_CONVECTION_H
#define CFD_CONVECTION_H
#include "finite_volume.h"
#include <vector>

// Integer order matches CONVECTION in pre/case.py.
enum Convection { Central, Upwind, LinearUpwind, Muscl, Quick, LimitedQuick, Tvd };

/// @brief Return q_face - q_U for the transported velocity component [m/s].
/// @param scheme Higher-order reconstruction selected in the case.
/// @param a,b Differences q_U-q_UU and q_D-q_U along the mass flow [m/s].
/// @return Half-cell extrapolation from the upstream cell center.
inline double increment(int scheme,double a,double b) {
    // Unlimited centered gradient and quadratic interpolation, respectively.
    if(scheme==LinearUpwind) return .25*(a+b);
    if(scheme==Quick) return .125*(a+3*b);

    // Revert to upwind at local extrema and on plateaus.
    if(a*b<=0.) return 0.;
    if(scheme==Muscl) return a*b/(a+b);  // Half the Van Leer slope
    double left=std::abs(a),right=std::abs(b);
    if(scheme==LimitedQuick) {
        double bound=std::min(left,right);
        return std::clamp(.125*(a+3*b),-bound,bound);
    }
    // Superbee limiter in difference form avoids division by a small slope.
    double slope=std::max(std::min(2*left,right),std::min(left,2*right));
    return std::copysign(.5*slope,b);
}

/// @brief Apply negative divergence of the deferred convective flux per unit depth.
/// @param b,c Local MPI geometry and wall velocities.
/// @param q Transported component (nx+2,ny+2) with current internal halos.
/// @param flow Signed east or north mass flow [kg/(m s)] with shared faces.
/// @param x True for x-normal faces, false for y-normal faces.
/// @param tangent True when transporting the wall-parallel component.
/// @param lower,upper Component at the two physical walls [m/s].
/// @param source Integrated momentum source (nx+2,ny+2) updated in place [N/m].
inline void correct_convection(const Block& b,const Case& c,Field& q,const Field& flow,
                               bool x,bool tangent,double lower,double upper,Field& source) {
    int n=x?b.nx:b.ny, lines=x?b.ny:b.nx;
    int minus=x?b.west:b.south, plus=x?b.east:b.north;
    auto value=[&](int k,int l) { return x?q[k][l]:q[l][k]; };

    // Use the same face value as the wall diffusion term. Reflection gives
    // q_G = q_P + 2 gamma (q_wall - q_P), with gamma=0 for free slip.
    double lo=tangent ? Case::tangential(x?c.slip_w:c.slip_s,x?c.dx:c.dy) : 1.;
    double hi=tangent ? Case::tangential(x?c.slip_e:c.slip_n,x?c.dx:c.dy) : 1.;
    for(int l=1;l<=lines;l++) {
        if(minus==MPI_PROC_NULL) {
            double ghost=(1.-2*lo)*value(1,l)+2*lo*lower;
            if(x) q[0][l]=ghost;
            else q[l][0]=ghost;
        }
        if(plus==MPI_PROC_NULL) {
            double ghost=(1.-2*hi)*value(n,l)+2*hi*upper;
            if(x) q[n+1][l]=ghost;
            else q[l][n+1]=ghost;
        }
    }

    // Send the second interior sample. A one-cell block forwards its first
    // halo, including the reflected wall sample when it touches a wall.
    std::vector<double> low(lines),high(lines),send(lines);
    for(int l=1;l<=lines;l++) send[l-1]=value(n-1,l);
    MPI_Sendrecv(send.data(),lines,MPI_DOUBLE,plus,11,low.data(),lines,MPI_DOUBLE,
                 minus,11,b.comm,MPI_STATUS_IGNORE);
    for(int l=1;l<=lines;l++) send[l-1]=value(2,l);
    MPI_Sendrecv(send.data(),lines,MPI_DOUBLE,minus,12,high.data(),lines,MPI_DOUBLE,
                 plus,12,b.comm,MPI_STATUS_IGNORE);

    // Sweep faces in positive coordinate order. Reuse the same signed flux
    // on both cells and skip physical faces with zero normal velocity.
    for(int l=1;l<=lines;l++) {
        double previous=0.;
        for(int k=minus==MPI_PROC_NULL?1:0;k<=n;k++) {
            double flux=x?flow[k][l]:flow[l][k];
            double correction=0.;
            if(flux!=0. && (k<n || plus!=MPI_PROC_NULL)) {
                double left=value(k,l),right=value(k+1,l);
                double a=flux>0. ? left-(k==0?low[l-1]:value(k-1,l))
                                 : right-(k==n?high[l-1]:value(k+2,l));
                double b_flow=flux>0. ? right-left : left-right;
                // At a truncated upstream stencil retain the donor-cell flux.
                // Global coordinates give both MPI owners the same decision.
                int upstream=(x?b.i0:b.j0)+k+(flux>0.?-1:2);
                int row=(x?b.j0:b.i0)+l;
                bool truncated=c.inlet && (upstream<1 || upstream>(x?c.nx:c.ny)
                                        || (x?c.solid(upstream,row):c.solid(row,upstream)));
                if(!truncated) correction=flux*increment(c.convection,a,b_flow);
            }
            if(k>0) {
                double& rhs=x?source[k][l]:source[l][k];
                rhs+=previous-correction;
            }
            previous=correction;
        }
    }
}
#endif
