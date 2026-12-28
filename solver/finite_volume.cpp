#include "convection.h"
/// @file finite_volume.cpp
/// @brief Collocated Cartesian finite volumes. Each rank owns one rectangular block.
#include "finite_volume.h"
#include "operators.h"
#include "multigrid.h"
#include <memory>
#include <fstream>
#include <iomanip>
#include <iostream>

Flow::Flow(const Block& b):
    u(b.field()),v(b.field()),p(b.field()),fx(b.field()),fy(b.field()) {}

namespace fv {
/// @brief Integrate the signed face flows for a single control volume.
/// @param f Shared oriented mass flows including west and south ghost strips.
/// @param i,j Local cell indices.
/// @return Net outward mass flow [kg/(m s)].
double outflow(const Flow& f,int i,int j) {
    return f.fx[i][j]-f.fx[i-1][j]+f.fy[i][j]-f.fy[i][j-1];
}

/// @brief Compute integrated pressure gradients using linear interior interpolation.
/// @param b,c Local mesh and case data.
/// @param p Input (nx+2,ny+2) pressure [Pa]. Wall pressure equals the adjacent value.
/// @param gx,gy Output arrays of the same shape, integrated forces per depth [N/m].
void gradient(const Block& b,const Case& c,Field& p,Field& gx,Field& gy) {
    b.exchange(p);
    for(int i=1;i<=b.nx;i++) {
        for(int j=1;j<=b.ny;j++) {
            int x=b.i0+i, y=b.j0+j;
            // At a solid face use p_P. At the outlet use zero relative face
            // pressure, equivalent to a reflected ghost with value -p_P.
            if(c.solid(x,y)) {
                gx[i][j]=gy[i][j]=0.;
                continue;
            }
            if(c.inlet && x==c.nx) {
                gx[i][j]=-.5*c.dy*(p[i][j]+p[i-1][j]);
                gy[i][j]=.5*c.dx*(p[i][j+(y<c.ny && !c.solid(x,y+1))]-p[i][j-(y>1 && !c.solid(x,y-1))]);
                continue;
            }
            gx[i][j]=.5*c.dy*(p[i+(x<c.nx && !c.solid(x+1,y))][j]-p[i-(x>1 && !c.solid(x-1,y))][j]);
            gy[i][j]=.5*c.dx*(p[i][j+(y<c.ny && !c.solid(x,y+1))]-p[i][j-(y>1 && !c.solid(x,y-1))]);
        }
    }
}

/// @brief Solve the closed or outlet-referenced pressure correction using distributed PCG.
/// @param b,c Cartesian partition and stopping controls.
/// @param a Positive face weights. The diagonal is their local sum.
/// @param rhs Negative integrated predicted imbalance (nx+2,ny+2).
/// @param dp Output pressure increment (nx+2,ny+2), closed cases pin global cell (0,0).
/// @param poisson Optional uniform Neumann inverse shared across sweeps.
/// @return Number of Krylov passes.
int pressure(const Block& b,const Case& c,const Stencil& a,const Field& rhs,Field& dp,Poisson* poisson,Multigrid* mg,double continuity) {
    Field r=b.field(), q=b.field(), aq=b.field(), z=b.field();
    dp.fill(0.);
    // A prescribed outlet pressure removes the null mode. Preserve the full
    // imbalance there so the outlet correction balances the imposed inflow.
    double total=0.;
    for(int i=1;i<=b.nx;i++)
        for(int j=1;j<=b.ny;j++) total+=rhs[i][j];
    double mean=c.inlet?0.:b.sum(total)/(double(c.nx)*c.ny);
    for(int i=1;i<=b.nx;i++)
        for(int j=1;j<=b.ny;j++) r[i][j]=rhs[i][j]-mean;

    // Keep the original inverse-diagonal stopping norm for either preconditioner.
    // The Krylov recurrence itself uses rᵀz with z = M⁻¹r.
    auto precondition = [&](double& defect) {
        if(mg) mg->apply(r,z);
        else if(poisson) poisson->apply(r,z);
        double local[2]={},global[2];
        for(int i=1;i<=b.nx;i++) {
            for(int j=1;j<=b.ny;j++) {
                double scaled=r[i][j]/a.p[i][j];
                if(!poisson && !mg) z[i][j]=scaled;
                local[0]+=r[i][j]*z[i][j];
                local[1]+=r[i][j]*scaled;
            }
        }
        MPI_Allreduce(local,global,2,MPI_DOUBLE,MPI_SUM,b.comm);
        defect=global[1];
        return global[0];
    };
    double norm;
    double rz=precondition(norm);
    for(int i=1;i<=b.nx;i++)
        for(int j=1;j<=b.ny;j++) q[i][j]=z[i][j];
    const double initial=norm;
    const double target=initial*c.pressure_tol*c.pressure_tol;
    int count=0;
    // On an adaptive sweep the largest integrated mass defect must also
    // satisfy the physical continuity budget before accepting the correction.
    auto pending = [&]() {
        if(norm>target) return true;
        if(!continuity) return false;
        double peak=0.,global=0.;
        for(int i=1;i<=b.nx;i++)
            for(int j=1;j<=b.ny;j++) peak=std::max(peak,std::abs(r[i][j]));
        MPI_Allreduce(&peak,&global,1,MPI_DOUBLE,MPI_MAX,b.comm);
        return global>=continuity;
    };
    while(count<c.max_cg && pending()) {
        // Apply the compact pressure stencil across process boundaries.
        b.exchange(q);
        double dot=0;
        for(int i=1;i<=b.nx;i++) {
            for(int j=1;j<=b.ny;j++) {
                aq[i][j]=a.p[i][j]*q[i][j]-a.neighbors(q,i,j);
                dot+=q[i][j]*aq[i][j];
            }
        }
        double divisor=b.sum(dot);
        if(!(divisor>0)) throw std::runtime_error("Invalid PCG direction");
        if(!(rz>0) || !std::isfinite(divisor)) throw std::runtime_error("PCG breakdown");
        double alpha=rz/divisor;
        for(int i=1;i<=b.nx;i++) {
            for(int j=1;j<=b.ny;j++) {
                dp[i][j]+=alpha*q[i][j];
                r[i][j]-=alpha*aq[i][j];

            }
        }
        double next=precondition(norm);
        for(int i=1;i<=b.nx;i++)
            for(int j=1;j<=b.ny;j++)
                q[i][j]=z[i][j]+next/rz*q[i][j];
        rz=next;
        count++;
    }
    if(!std::isfinite(norm) || pending()) {
        if(b.rank==0) std::cerr<<"Pressure PCG ("<<(mg?"multigrid":poisson?"cosine":"jacobi")<<"): iterations="<<count
            <<" relative residual="<<std::sqrt(norm/initial)<<" target="<<c.pressure_tol<<std::endl;
        throw std::runtime_error("Pressure PCG failed: check residual, pressure_iterations and preconditioner.");
    }
    if(c.inlet) return count;  // The outlet already fixes the pressure datum.
    double gauge=b.rank==0 ? dp[1][1] : 0.;
    MPI_Bcast(&gauge,1,MPI_DOUBLE,0,b.comm);
    for(int i=1;i<=b.nx;i++)
        for(int j=1;j<=b.ny;j++) dp[i][j]-=gauge;
    return count;
}

/// @brief Assemble relaxed momentum on one rank with shared convective fluxes.
/// @param b,c Block and case data.
/// @param f Corrected advecting flows and old velocities.
/// @param a,bu,bv Output stencil and two sources on (nx+2,ny+2) arrays.
/// @param gx,gy Integrated pressure derivatives on owned cells.
/// @param d Output predictor mobility V/aP, including relaxation.
void assemble(const Block& b,const Case& c,Flow& f,Momentum& a,Field& bu,Field& bv,
              const Field& gx,const Field& gy,Pair& d) {
    double dx=c.mu*c.dy/c.dx, dy=c.mu*c.dx/c.dy;
    // Tangential conductance at a distance h/2 + L. Evaluate once per
    // assembly because coarse startup uses different physical grid spacings.
    double dw=2*dx*Case::tangential(c.slip_w,c.dx);
    double de=2*dx*Case::tangential(c.slip_e,c.dx);
    double ds=2*dy*Case::tangential(c.slip_s,c.dy);
    double dn=2*dy*Case::tangential(c.slip_n,c.dy);
    for(int i=1;i<=b.nx;i++) {
        for(int j=1;j<=b.ny;j++) {
            int x=i+b.i0,y=j+b.j0;
            // Eliminate solid unknowns with a unit row and no fluid coupling.
            if(c.solid(x,y)) {
                a.w[i][j]=a.e[i][j]=a.s[i][j]=a.n[i][j]=0.;
                a.p[i][j]=a.pv[i][j]=1.;
                bu[i][j]=bv[i][j]=d.u[i][j]=d.v[i][j]=0.;
                continue;
            }
            bool west=x==1 || c.solid(x-1,y);
            bool south=y==1 || c.solid(x,y-1);
            // Each neighbor contributes D + max(-F,0) for outward flow F.
            auto weight=[&](double diffusion,double flow) {
                return diffusion+.5*((c.convection==Central?0.:std::abs(flow))-flow);
            };
            a.w[i][j]=!west ? weight(dx,-f.fx[i-1][j]) : 0.;
            a.e[i][j]=c.open_x(x,y) ? weight(dx,f.fx[i][j]) : 0.;
            a.s[i][j]=!south ? weight(dy,-f.fy[i][j-1]) : 0.;
            a.n[i][j]=c.open_y(x,y) ? weight(dy,f.fy[i][j]) : 0.;

            // Internal bodies retain no slip. On the domain perimeter only
            // the tangential component can lose shear. Opposite face terms
            // add independently at corners and in narrow passages.
            double inflow=x==1 ? c.rho*c.dy*c.inlet : 0.;
            double base=a.w[i][j]+a.e[i][j]+a.s[i][j]+a.n[i][j]+outflow(f,i,j)+inflow;
            base+=2*dx*(c.solid(x-1,y)+c.solid(x+1,y))
                 +2*dy*(c.solid(x,y-1)+c.solid(x,y+1));
            bool left=x==1, right=x==c.nx && !c.inlet;
            bool bottom=y==1, top=y==c.ny;
            double au=base+2*dx*(left+right)+ds*bottom+dn*top;
            double av=base+2*dy*(bottom+top)+dw*left+de*right;

            // Relax each physical row after eliminating its boundary values.
            a.p[i][j]=au/c.alpha;
            a.pv[i][j]=av/c.alpha;
            bu[i][j]=(a.p[i][j]-au)*f.u[i][j]-gx[i][j]+ds*bottom*c.south+dn*top*c.north;
            bv[i][j]=(a.pv[i][j]-av)*f.v[i][j]-gy[i][j]+dw*left*c.west+de*right*c.east;
            if(left) bu[i][j]+=(2*dx+inflow)*c.inlet;
            d.u[i][j]=c.dx*c.dy/a.p[i][j];
            d.v[i][j]=c.dx*c.dy/a.pv[i][j];
        }
    }

    // Freeze the reconstruction at the current nonlinear iterate.
    if(c.convection>Upwind) {
        correct_convection(b,c,f.u,f.fx,true,false,0.,0.,bu);
        correct_convection(b,c,f.u,f.fy,false,true,c.south,c.north,bu);
        correct_convection(b,c,f.v,f.fx,true,true,c.west,c.east,bv);
        correct_convection(b,c,f.v,f.fy,false,false,0.,0.,bv);
    }
}

/// @brief Predict oriented shared mass flows using momentum interpolation.
/// @param b,c Local ownership and physical settings.
/// @param f Cell fields and output x/y face mass flows.
/// @param d Relaxed velocity response (nx+2,ny+2).
/// @param gx,gy Integrated cell pressure gradient arrays with halos.
/// @param a Output pressure matrix (positive internal face conductances).
void faces(const Block& b,const Case& c,Flow& f,Pair& d,Field& gx,Field& gy,Stencil& a) {
    b.exchange(d.u);
    b.exchange(d.v);
    b.exchange(f.u);
    b.exchange(f.v);
    b.exchange(gx);
    b.exchange(gy);
    double volume=c.dx*c.dy;
    for(int i=1;i<=b.nx;i++) {
        for(int j=1;j<=b.ny;j++) {
            if(c.open_x(b.i0+i,b.j0+j)) {
                double h=f.u[i][j]+f.u[i+1][j]+(d.u[i][j]*gx[i][j]+d.u[i+1][j]*gx[i+1][j])/volume;
                a.e[i][j]=.5*c.rho*c.dy/c.dx*(d.u[i][j]+d.u[i+1][j]);
                f.fx[i][j]=.5*c.rho*c.dy*h-a.e[i][j]*(f.p[i+1][j]-f.p[i][j]);
            }
            if(c.open_y(b.i0+i,b.j0+j)) {
                double h=f.v[i][j]+f.v[i][j+1]+(d.v[i][j]*gy[i][j]+d.v[i][j+1]*gy[i][j+1])/volume;
                a.n[i][j]=.5*c.rho*c.dx/c.dy*(d.v[i][j]+d.v[i][j+1]);
                f.fy[i][j]=.5*c.rho*c.dx*h-a.n[i][j]*(f.p[i][j+1]-f.p[i][j]);
            }
        }
    }
    // The outlet pressure is known at half a cell from the last center.
    if(c.inlet && b.i0+b.nx==c.nx) {
        int i=b.nx;
        for(int j=1;j<=b.ny;j++) {
            a.e[i][j]=2*c.rho*c.dy*d.u[i][j]/c.dx;
            f.fx[i][j]=c.rho*c.dy*(f.u[i][j]+d.u[i][j]*gx[i][j]/volume)+a.e[i][j]*f.p[i][j];
        }
    }
    b.exchange(f.fx);
    b.exchange(f.fy);
}

/// @brief Copy owned positive face coefficients and form the local diagonal.
/// @param b Block with shared Cartesian interfaces.
/// @param a Local (nx+2,ny+2) pressure stencil with east and north weights.
void complete_matrix(const Block& b,const Case& c,Stencil& a) {
    b.exchange(a.e);
    b.exchange(a.n);
    for(int i=1;i<=b.nx;i++) {
        for(int j=1;j<=b.ny;j++) {
            if(c.solid(b.i0+i,b.j0+j)) {
                a.p[i][j]=1.;
                a.w[i][j]=a.s[i][j]=a.e[i][j]=a.n[i][j]=0.;
                continue;
            }
            a.w[i][j]=a.e[i-1][j];
            a.s[i][j]=a.n[i][j-1];
            a.p[i][j]=a.w[i][j]+a.e[i][j]+a.s[i][j]+a.n[i][j];
        }
    }
}

/// @brief Assemble the pressure response from the cell mobility of the selected method.
/// @param b,c Cartesian layout and physical controls.
/// @param d Local (nx+2,ny+2) cell mobility V/aP.
/// @param a Output Neumann pressure stencil on each owned cell.
void conductance(const Block& b,const Case& c,Pair& d,Stencil& a) {
    b.exchange(d.u);
    b.exchange(d.v);
    for(int i=1;i<=b.nx;i++) {
        for(int j=1;j<=b.ny;j++) {
            if(c.open_x(b.i0+i,b.j0+j)) a.e[i][j]=.5*c.rho*c.dy/c.dx*(d.u[i][j]+d.u[i+1][j]);
            if(c.open_y(b.i0+i,b.j0+j)) a.n[i][j]=.5*c.rho*c.dx/c.dy*(d.v[i][j]+d.v[i][j+1]);
        }
    }
    if(c.inlet && b.i0+b.nx==c.nx)
        for(int j=1;j<=b.ny;j++) a.e[b.nx][j]=2*c.rho*c.dy*d.u[b.nx][j]/c.dx;
    complete_matrix(b,c,a);
}
} // Local numerical operations

using namespace fv;

bool solve(const Block& b,const Case& c,Flow& f) {
    // Cache the transform geometry once. The physical operator still changes every sweep.
    std::unique_ptr<Poisson> poisson;
    if(c.preconditioner==Case::Cosine) poisson=std::make_unique<Poisson>(b,c.nx,c.ny,c.dx,c.dy);
    Momentum a(b);
    Stencil laplace(b);
    Pair d(b);
    Field bu=b.field(),bv=b.field(),gx=b.field(),gy=b.field();
    Field dp=b.field(),rhs=b.field(),u_next=b.field(),v_next=b.field();
    double volume=c.dx*c.dy;
    double speed=std::max({c.inlet,std::abs(c.north),std::abs(c.south),std::abs(c.west),std::abs(c.east)});
    if(speed==0) speed=c.mu/c.rho;
    std::ofstream history;
    double start=MPI_Wtime();
    if(b.rank==0) {
        history.open(c.coarse_grid?"coarse_history.csv":"history.csv");
        history.exceptions(std::ios::failbit|std::ios::badbit);
        history<<"iteration,u,v,predicted_div,corrected_div,cg,seconds,pressure_target,pseudo_cfl\n"<<std::setprecision(16);
    }
    gradient(b,c,f.p,gx,gy);
    assemble(b,c,f,a,bu,bv,gx,gy,d);
    double courant=c.pseudo_cfl,previous=0.;
    Case controls=c;
    if(c.adaptive) controls.pressure_tol=std::max(.05,c.pressure_tol);
    for(int step=1;step<=c.max_iter;step++) {
        // Freeze the old iterate in the pseudo-time source for all sweeps.
        // Evaluate the physical residual after reassembly without this term.
        if(courant>0.) {
            double mass=c.rho*volume*speed/(courant*std::min(c.dx,c.dy));
            for(int i=1;i<=b.nx;i++)
                for(int j=1;j<=b.ny;j++) {
                    if(c.solid(b.i0+i,b.j0+j)) continue;
                    a.p[i][j]+=mass;
                    a.pv[i][j]+=mass;
                    bu[i][j]+=mass*f.u[i][j];
                    bv[i][j]+=mass*f.v[i][j];
                    d.u[i][j]=volume/a.p[i][j];
                    d.v[i][j]=volume/a.pv[i][j];
                }
        }

        // Use double buffering to keep the iteration independent of rank boundaries.
        for(int sweep=0;sweep<c.sweeps;sweep++) {
            b.exchange(f.u);
            b.exchange(f.v);
            for(int i=1;i<=b.nx;i++) {
                for(int j=1;j<=b.ny;j++) {
                    u_next[i][j]=(a.neighbors(f.u,i,j)+bu[i][j])/a.p[i][j];
                    v_next[i][j]=(a.neighbors(f.v,i,j)+bv[i][j])/a.pv[i][j];
                }
            }
            std::swap(f.u,u_next);
            std::swap(f.v,v_next);
        }

        // Enforce continuity with one pressure problem spanning all ranks.
        faces(b,c,f,d,gx,gy,laplace);
        if(c.simplec) {
            // Approximate the neighboring correction by the local cell increment.
            for(int i=1;i<=b.nx;i++) {
                for(int j=1;j<=b.ny;j++) {
                    double sum=a.w[i][j]+a.e[i][j]+a.s[i][j]+a.n[i][j];
                    double row_u=a.p[i][j]-sum, row_v=a.pv[i][j]-sum;
                    if(!(row_u>0 && row_v>0)) throw std::runtime_error("Nonpositive SIMPLEC row sum");
                    d.u[i][j]=volume/row_u;
                    d.v[i][j]=volume/row_v;
                }
            }
            conductance(b,c,d,laplace);
        }
        else complete_matrix(b,c,laplace);
        double local[4]={}, global[4];
        for(int i=1;i<=b.nx;i++)
            for(int j=1;j<=b.ny;j++) {
                rhs[i][j]=-outflow(f,i,j);
                local[2]=std::max(local[2],std::abs(rhs[i][j]));
            }
        // Refresh the Galerkin operators after the momentum mobility changes.
        std::unique_ptr<Multigrid> mg;
        if(c.preconditioner==Case::Multigrid)
            mg=std::make_unique<Multigrid>(b,laplace,std::clamp(c.sx-b.i0,0,b.nx),
                                           std::clamp(c.sy-b.j0,0,b.ny));
        double budget=c.adaptive ? .5*c.tol*c.rho*volume*speed : 0.;
        int cg=pressure(b,controls,laplace,rhs,dp,poisson.get(),mg.get(),budget);
        gradient(b,c,dp,gx,gy);
        for(int i=1;i<=b.nx;i++) {
            for(int j=1;j<=b.ny;j++) {
                f.fx[i][j]-=laplace.e[i][j]*(dp[i+1][j]-dp[i][j]);
                f.fy[i][j]-=laplace.n[i][j]*(dp[i][j+1]-dp[i][j]);
                f.u[i][j]-=d.u[i][j]*gx[i][j]/volume;
                f.v[i][j]-=d.v[i][j]*gy[i][j]/volume;
                f.p[i][j]+=c.beta*dp[i][j];
            }
        }

        // Refresh the physical equations. The relaxation source cancels at this state.
        for(Field* q : {&f.fx,&f.fy,&f.u,&f.v}) b.exchange(*q);
        gradient(b,c,f.p,gx,gy);
        assemble(b,c,f,a,bu,bv,gx,gy,d);
        for(int i=1;i<=b.nx;i++) {
            for(int j=1;j<=b.ny;j++) {
                double ru=a.p[i][j]*f.u[i][j]-a.neighbors(f.u,i,j)-bu[i][j];
                double rv=a.pv[i][j]*f.v[i][j]-a.neighbors(f.v,i,j)-bv[i][j];
                if(!std::isfinite(ru+rv+f.p[i][j]+outflow(f,i,j)))
                    throw std::runtime_error("Nonfinite flow field");
                local[0]=std::max(local[0],std::abs(ru));
                local[1]=std::max(local[1],std::abs(rv));
                local[3]=std::max(local[3],std::abs(outflow(f,i,j)));
            }
        }
        MPI_Allreduce(local,global,4,MPI_DOUBLE,MPI_MAX,b.comm);
        for(int k=0;k<4;k++) global[k]/=c.rho*volume*speed*(k<2?speed:1.);
        double worst=*std::max_element(global,global+4);
        // The pseudo diagonal changes the collocated face interpolation as
        // well as the predictor. Require an unmodified sweep at convergence.
        bool done=worst<c.tol && courant==0.;
        if(b.rank==0) {
            double elapsed=MPI_Wtime()-start;
            history<<step;
            for(double error:global) history<<','<<error;
            history<<','<<cg<<','<<elapsed<<','<<controls.pressure_tol<<','<<courant<<std::endl;
            if(step==1 || step%c.interval==0 || done || step==c.max_iter) {
                std::cout<<"\n"<<std::string(90,'-')<<"\nSteady sweep "<<step<<" / "<<c.max_iter
                         <<std::scientific<<std::setprecision(5)
                         <<"\n    u momentum residual      = "<<global[0]
                         <<"\n    v momentum residual      = "<<global[1]
                         <<"\n    Continuity before        = "<<global[2]
                         <<"\n    PCG iterations           = "<<cg
                         <<std::defaultfloat<<std::setprecision(8)
                         <<"\n    Total run wall time      = "<<elapsed<<" s\n"
                         <<std::string(90,'-')<<std::endl;
            }
        }
        if(done) return true;
        // Tighten relative pressure accuracy as the scaled flow defect decays.
        if(c.adaptive)
            controls.pressure_tol=std::max(c.pressure_tol,std::min(.05,.05*std::sqrt(worst)));
        if(courant && (courant>=c.pseudo_max || worst<10*c.tol))
            courant=0.;
        else if(courant && previous>0.) {
            double factor=worst>1.2*previous ? .5 : 1.15;
            courant=std::clamp(courant*factor,c.pseudo_cfl,c.pseudo_max);
        }
        previous=worst;
    }
    return false;
}

void save_block(const Block& b,const Case& c,const Flow& f,const std::string& prefix) {
    std::ofstream file(prefix+"block_"+std::to_string(b.rank)+".bin",std::ios::binary);
    file.exceptions(std::ios::failbit|std::ios::badbit);
    int bounds[]={b.i0,b.j0,b.nx,b.ny};
    file.write(reinterpret_cast<char*>(bounds),sizeof(bounds));
    // Export only owned cells plus four oriented fluxes for interface auditing.
    for(int i=1;i<=b.nx;i++)
        for(int j=1;j<=b.ny;j++) {
            double data[]={f.u[i][j],f.v[i][j],f.p[i][j]+c.outlet,f.fx[i-1][j],f.fx[i][j],f.fy[i][j-1],f.fy[i][j]};
            file.write(reinterpret_cast<char*>(data),sizeof(data));
        }
    file.close();
}
