/// @file multigrid.cpp
/// @brief Conservative pressure aggregation on Cartesian MPI blocks.
#include "multigrid.h"

namespace fv {
/// @brief Pair adjacent cells independently on each side of a solid edge.
/// @param n,edge Local axis length and split position in cells.
/// @return One-based parent indices with entry zero reserved for the halo.
static std::vector<int> parents(int n,int edge) {
    std::vector<int> index(n+1);
    for(int k=1;k<=n;k++)
        index[k]=k<=edge ? (k+1)/2 : (edge+1)/2+(k-edge+1)/2;
    return index;
}

Multigrid::Multigrid(const Block& block,const Stencil& stencil,int sx,int sy):
    b(block),a(stencil),work(b.field()),pivot(b.field()),
    x(parents(b.nx,sx)),y(parents(b.ny,sy)) {
    // Factor each local tridiagonal once per pressure assembly. Couplings
    // to other ranks remain in the residual, outside the local line inverse.
    for(int i=1;i<=b.nx;i++)
        for(int j=1;j<=b.ny;j++) {
            double diagonal=a.p[i][j];
            if(j>1) diagonal-=a.s[i][j]*a.n[i][j-1]*pivot[i][j-1];
            pivot[i][j]=diagonal>0. ? 1./diagonal : 0.;
        }

    // All ranks descend together, even when a block contains only solid.
    double size=b.sum(x.back()*y.back());
    if(size<=64 || size==b.sum(b.nx*b.ny)) return;
    coarse=std::make_unique<Block>(b,x.back(),y.back());
    matrix=std::make_unique<Stencil>(*coarse);
    load=coarse->field();
    correction=coarse->field();

    // Galerkin product Pᵀ A P for constant interpolation: internal faces
    // cancel. Sum exterior weights and retain the outlet diagonal separately.
    for(int i=1;i<=b.nx;i++) {
        for(int j=1;j<=b.ny;j++) {
            int I=x[i],J=y[j];
            if(i==1 || I!=x[i-1]) matrix->w[I][J]+=a.w[i][j];
            if(i==b.nx || I!=x[i+1]) matrix->e[I][J]+=a.e[i][j];
            if(j==1 || J!=y[j-1]) matrix->s[I][J]+=a.s[i][j];
            if(j==b.ny || J!=y[j+1]) matrix->n[I][J]+=a.n[i][j];
            // Solid identity rows must not pin mixed aggregates at a curved edge.
            // Only active cells contribute mass conductances to their parent.
        }
    }
    for(int i=1;i<=coarse->nx;i++)
        for(int j=1;j<=coarse->ny;j++) {
            double row=matrix->w[i][j]+matrix->e[i][j]+matrix->s[i][j]+matrix->n[i][j];
            matrix->p[i][j]=row>0. ? row : 1.;
        }
    child=std::make_unique<Multigrid>(*coarse,*matrix,x[sx],y[sy]);
}

void Multigrid::smooth(const Field& rhs,Field& q) {
    b.exchange(q);
    for(int i=1;i<=b.nx;i++) {
        // Solve B delta = r along y using the cached Thomas pivots.
        for(int j=1;j<=b.ny;j++) {
            double r=rhs[i][j]+a.neighbors(q,i,j)-a.p[i][j]*q[i][j];
            work[i][j]=(r+a.s[i][j]*work[i][j-1])*pivot[i][j];
        }
        for(int j=b.ny;j>=1;j--)
            work[i][j]+=pivot[i][j]*a.n[i][j]*work[i][j+1];
    }
    // Delay updates until every line sees the same input iterate.
    for(int i=1;i<=b.nx;i++)
        for(int j=1;j<=b.ny;j++) q[i][j]+=(2./3.)*work[i][j];
}

void Multigrid::apply(const Field& rhs,Field& result) {
    result.fill(0.);
    if(!child) {
        // A fixed sweep count keeps this preconditioner linear for PCG.
        for(int pass=0;pass<18;pass++) smooth(rhs,result);
        return;
    }
    smooth(rhs,result);
    b.exchange(result);
    load.fill(0.);
    for(int i=1;i<=b.nx;i++)
        for(int j=1;j<=b.ny;j++)
            if(a.w[i][j]+a.e[i][j]+a.s[i][j]+a.n[i][j]>0.)
                load[x[i]][y[j]]+=rhs[i][j]+a.neighbors(result,i,j)-a.p[i][j]*result[i][j];

    // Restriction sums cell balances. Its transpose injects the correction.
    child->apply(load,correction);
    for(int i=1;i<=b.nx;i++)
        for(int j=1;j<=b.ny;j++)
            if(a.w[i][j]+a.e[i][j]+a.s[i][j]+a.n[i][j]>0.)
                result[i][j]+=correction[x[i]][y[j]];
    smooth(rhs,result);
}
}
