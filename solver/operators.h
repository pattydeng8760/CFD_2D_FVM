#ifndef CFD_OPERATORS_H
#define CFD_OPERATORS_H
#include "finite_volume.h"
#include "poisson.h"

namespace fv {
class Multigrid;
/// @brief Paired cell-centered quantities with halo storage.
struct Pair {
    Field u,v;
    explicit Pair(const Block& b):u(b.field()),v(b.field()) {}
};
/// @brief Local five-point equation in positive neighbor coefficient form.
struct Stencil {
    Field p,w,e,s,n;
    explicit Stencil(const Block& b):
        p(b.field()),w(b.field()),e(b.field()),s(b.field()),n(b.field()) {}

    /// @param q Local scalar (nx+2,ny+2) with up-to-date ghosts.
    /// @param i,j Owned cell indices.
    /// @return Sum of neighboring coefficient-value products.
    double neighbors(const Field& q,int i,int j) const {
        return w[i][j]*q[i-1][j]+e[i][j]*q[i+1][j]+s[i][j]*q[i][j-1]+n[i][j]*q[i][j+1];
    }
};


/// @brief Shared off-diagonal coefficients with component-specific wall terms.
/// The inherited p is the u diagonal. Pressure uses a separate scalar Stencil.
struct Momentum : Stencil {
    Field pv;
    explicit Momentum(const Block& b):Stencil(b),pv(b.field()) {}
};

/// @brief Shared steady and transient operators. All cell fields include one halo.
double outflow(const Flow&,int,int);
void gradient(const Block&,const Case&,Field&,Field&,Field&);
int pressure(const Block&,const Case&,const Stencil&,const Field&,Field&,Poisson*,Multigrid* = nullptr,double = 0.);
void assemble(const Block&,const Case&,Flow&,Momentum&,Field&,Field&,const Field&,const Field&,Pair&);
void complete_matrix(const Block&,const Case&,Stencil&);
void conductance(const Block&,const Case&,Pair&,Stencil&);
void faces(const Block&,const Case&,Flow&,Pair&,Field&,Field&,Stencil&);
}
#endif
