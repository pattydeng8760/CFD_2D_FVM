/// @file time_stepping.cpp
/// @brief Distributed PISO predictors and conservative physical-time updates.
#include "time_stepping.h"
#include "operators.h"
#include "multigrid.h"
#include <fstream>
#include <ctime>
#include <iostream>
#include <iomanip>
#include <memory>
#include <filesystem>

namespace {
using namespace fv;


/// @brief Compute global cell and face advection rates before accepting a state.
/// @param b,c Cartesian partition and physical time controls.
/// @param f Local cell velocities and oriented shared mass flows.
/// @return Maximum directional Courant estimate across the domain.
double courant(const Block& b,const Case& c,const Flow& f) {
    double maxima[4]={std::max({c.inlet,std::abs(c.north),std::abs(c.south)}),
                      std::max(std::abs(c.west),std::abs(c.east)),0.,0.}, global[4];
    for(int i=1;i<=b.nx;i++) {
        for(int j=1;j<=b.ny;j++) {
            if(!std::isfinite(f.u[i][j]+f.v[i][j]+f.p[i][j]+f.fx[i][j]+f.fy[i][j]))
                throw std::runtime_error("Nonfinite transient field");
            maxima[0]=std::max(maxima[0],std::abs(f.u[i][j]));
            maxima[1]=std::max(maxima[1],std::abs(f.v[i][j]));
            maxima[2]=std::max(maxima[2],std::abs(f.fx[i][j]));
            maxima[3]=std::max(maxima[3],std::abs(f.fy[i][j]));
        }
    }
    MPI_Allreduce(maxima,global,4,MPI_DOUBLE,MPI_MAX,b.comm);
    double rate=std::max(global[0]/c.dx+global[1]/c.dy,(global[2]+global[3])/(c.rho*c.dx*c.dy));
    double budget=rate;
    if(c.method!="backward_euler" && c.method!="crank_nicolson") {
        budget+=3*c.mu/c.rho*(1/(c.dx*c.dx)+1/(c.dy*c.dy));
        if(c.method=="ab2") budget*=2;
    }
    if(c.dt*budget>c.cfl_limit)
        throw std::runtime_error("CFL limit exceeded. Estimated maximum dt [s] = "+std::to_string(c.cfl_limit/budget));
    return c.dt*rate;
}

/// @brief Reuse the unrelaxed spatial equations at one evaluation time.
/// @param b,c MPI geometry and unrelaxed controls.
/// @param f Stage state including the corrected face flows.
/// @param a,source Output spatial matrix and integrated wall force.
/// @param force Output nonpressure force per unit depth (nx+2,ny+2) per component.
void transport(const Block& b,const Case& c,Flow& f,Momentum& a,Pair& source,Pair& force) {
    for(Field* q:{&f.u,&f.v,&f.fx,&f.fy}) b.exchange(*q);
    Field zero=b.field();
    Pair scratch(b);
    assemble(b,c,f,a,source.u,source.v,zero,zero,scratch);
    for(int i=1;i<=b.nx;i++) {
        for(int j=1;j<=b.ny;j++) {
            force.u[i][j]=source.u[i][j]+a.neighbors(f.u,i,j)-a.p[i][j]*f.u[i][j];
            force.v[i][j]=source.v[i][j]+a.neighbors(f.v,i,j)-a.pv[i][j]*f.v[i][j];
        }
    }
}

/// @brief Advance one stage from a fixed old state and correct the implicit neighbor response.
/// @param b,c Distributed ownership and physical parameters.
/// @param f Mutable stage fields. old contains the accepted state at t_n.
/// @param known Known transport contribution for both components [N/m].
/// @param h,theta Stage duration [s] and fraction of new transport.
/// @param poisson Optional pressure preconditioner shared across timesteps.
/// @param report Output maxima for u, v, predicted and corrected divergence.
/// @param cg Accumulated PCG work including all inner passes.
/// @return Number of momentum assemblies used for nonlinear prediction.
int stage(const Block& b,const Case& c,Flow& f,const Flow& old,const Pair& known,
          double h,double theta,Poisson* poisson,double* report,int& cg) {
    double volume=c.dx*c.dy, mass=c.rho*volume/h;
    double speed=std::max({c.inlet,std::abs(c.north),std::abs(c.south),std::abs(c.east),
                           std::abs(c.west),c.mu/(c.rho*std::max(c.nx*c.dx,c.ny*c.dy))});
    Momentum a(b);
    Stencil laplace(b);
    Pair d(b);
    Pair source(b),force(b),grad(b),next(b),increment(b),delta(b),previous(b);
    Field rhs=b.field(),dp=b.field();
    // Retain complete iterates only for a stalled implicit stage.
    std::unique_ptr<Flow> prior;
    double defect=0.;
    for(int outer=1;outer<=c.max_outer;outer++) {
        // After eight unsuccessful passes, damp the nonlinear iteration only.
        // Store owned unknowns separately because field copies share storage.
        if(outer==9) prior=std::make_unique<Flow>(b);
        if(prior) {
            for(int i=1;i<=b.nx;i++)
                for(int j=1;j<=b.ny;j++) {
                    prior->u[i][j]=f.u[i][j];
                    prior->v[i][j]=f.v[i][j];
                    prior->p[i][j]=f.p[i][j];
                }
        }
        // Freeze the current advecting flux and add the physical mass diagonal.
        if(theta) transport(b,c,f,a,source,force);
        gradient(b,c,f.p,grad.u,grad.v);
        for(int i=1;i<=b.nx;i++) {
            for(int j=1;j<=b.ny;j++) {
                a.p[i][j]=mass+theta*a.p[i][j];
                a.pv[i][j]=mass+theta*a.pv[i][j];
                for(Field* q:{&a.w,&a.e,&a.s,&a.n}) (*q)[i][j]*=theta;
                if(!(a.p[i][j]>0 && a.pv[i][j]>0)) throw std::runtime_error("Invalid transient diagonal");
                d.u[i][j]=volume/a.p[i][j];
                d.v[i][j]=volume/a.pv[i][j];
                source.u[i][j]=mass*old.u[i][j]+known.u[i][j]+theta*source.u[i][j]-grad.u[i][j];
                source.v[i][j]=mass*old.v[i][j]+known.v[i][j]+theta*source.v[i][j]-grad.v[i][j];
                previous.u[i][j]=f.fx[i][j];
                previous.v[i][j]=f.fy[i][j];
            }
        }

        // Explicit stages have a diagonal predictor. Implicit stages use Jacobi sweeps.
        for(int pass=0;pass<(theta?c.sweeps:1);pass++) {
            b.exchange(f.u);
            b.exchange(f.v);
            for(int i=1;i<=b.nx;i++) {
                for(int j=1;j<=b.ny;j++) {
                    next.u[i][j]=(source.u[i][j]+a.neighbors(f.u,i,j))/a.p[i][j];
                    next.v[i][j]=(source.v[i][j]+a.neighbors(f.v,i,j))/a.pv[i][j];
                }
            }
            std::swap(f.u,next.u);
            std::swap(f.v,next.v);
        }

        // Interpolate the pressure-free momentum predictor with the same
        // diagonal used for projection. Treat the old face flux separately
        // so the time derivative retains its conservative face history.
        b.exchange(f.u);
        b.exchange(f.v);
        conductance(b,c,d,laplace);
        for(int i=1;i<=b.nx;i++) {
            for(int j=1;j<=b.ny;j++) {
                // Explicit and trapezoidal stages use the full time-integrated
                // force to preserve the time centering of the face update.
                if(theta!=1.) {
                    increment.u[i][j]=(source.u[i][j]+grad.u[i][j]+a.neighbors(f.u,i,j)
                                      -a.p[i][j]*f.u[i][j])/mass+f.u[i][j]-old.u[i][j];
                    increment.v[i][j]=(source.v[i][j]+grad.v[i][j]+a.neighbors(f.v,i,j)
                                      -a.pv[i][j]*f.v[i][j])/mass+f.v[i][j]-old.v[i][j];
                    if(c.open_x(b.i0+i,b.j0+j)) f.fx[i][j]=old.fx[i][j]-h*c.dy/c.dx*(f.p[i+1][j]-f.p[i][j]);
                    if(c.inlet && i+b.i0==c.nx)
                        f.fx[i][j]=old.fx[i][j]+2*h*c.dy/c.dx*f.p[i][j];
                    if(c.open_y(b.i0+i,b.j0+j)) f.fy[i][j]=old.fy[i][j]-h*c.dx/c.dy*(f.p[i][j+1]-f.p[i][j]);
                    continue;
                }
                increment.u[i][j]=(source.u[i][j]+grad.u[i][j]+a.neighbors(f.u,i,j)
                                  -mass*old.u[i][j])/a.p[i][j];
                increment.v[i][j]=(source.v[i][j]+grad.v[i][j]+a.neighbors(f.v,i,j)
                                  -mass*old.v[i][j])/a.pv[i][j];
                // Convert old mass flow per depth to a pressure difference [Pa].
                if(c.open_x(b.i0+i,b.j0+j))
                    f.fx[i][j]=laplace.e[i][j]*(old.fx[i][j]*c.dx/(h*c.dy)
                                               -(f.p[i+1][j]-f.p[i][j]));
                if(c.inlet && i+b.i0==c.nx)
                    f.fx[i][j]=laplace.e[i][j]*(old.fx[i][j]*c.dx/(2*h*c.dy)+f.p[i][j]);
                if(c.open_y(b.i0+i,b.j0+j))
                    f.fy[i][j]=laplace.n[i][j]*(old.fy[i][j]*c.dy/(h*c.dx)
                                               -(f.p[i][j+1]-f.p[i][j]));
            }
        }
        // The mobility is fixed for all correctors of this predictor.
        std::unique_ptr<Multigrid> mg;
        if(c.preconditioner==Case::Multigrid)
            mg=std::make_unique<Multigrid>(b,laplace,std::clamp(c.sx-b.i0,0,b.nx),
                                           std::clamp(c.sy-b.j0,0,b.ny));
        double local[5]={},global[5];
        for(int pass=0;pass<(theta?c.correctors:1);pass++) {
            b.exchange(increment.u);
            b.exchange(increment.v);
            for(int i=1;i<=b.nx;i++) {
                for(int j=1;j<=b.ny;j++) {
                    if(c.open_x(b.i0+i,b.j0+j)) f.fx[i][j]+=.5*c.rho*c.dy*(increment.u[i][j]+increment.u[i+1][j]);
                    if(c.inlet && i+b.i0==c.nx)
                        f.fx[i][j]+=c.rho*c.dy*increment.u[i][j];
                    if(c.open_y(b.i0+i,b.j0+j)) f.fy[i][j]+=.5*c.rho*c.dx*(increment.v[i][j]+increment.v[i][j+1]);
                }
            }
            // Relax the trapezoidal face residual by the ratio of implicit
            // to transient mobility. Keep the full centered force at convergence.
            if(theta==.5 && pass==0) {
                for(int i=1;i<=b.nx;i++) {
                    for(int j=1;j<=b.ny;j++) {
                        double wx=laplace.e[i][j]*c.dx/(h*c.dy);
                        if(c.inlet && b.i0+i==c.nx) wx*=.5;
                        double wy=laplace.n[i][j]*c.dy/(h*c.dx);
                        f.fx[i][j]=previous.u[i][j]+wx*(f.fx[i][j]-previous.u[i][j]);
                        f.fy[i][j]=previous.v[i][j]+wy*(f.fy[i][j]-previous.v[i][j]);
                    }
                }
            }
            b.exchange(f.fx);
            b.exchange(f.fy);
            for(int i=1;i<=b.nx;i++)
                for(int j=1;j<=b.ny;j++) {
                    rhs[i][j]=-outflow(f,i,j);
                    if(pass==0) local[2]=std::max(local[2],std::abs(rhs[i][j]));
                }
            // The pressure residual is the remaining cell mass imbalance.
            // Reserve half the corrected divergence tolerance for roundoff.
            double budget=.5*c.tol*c.rho*volume*speed;
            cg+=pressure(b,c,laplace,rhs,dp,poisson,mg.get(),budget);
            gradient(b,c,dp,grad.u,grad.v);
            for(int i=1;i<=b.nx;i++) {
                for(int j=1;j<=b.ny;j++) {
                    f.fx[i][j]-=laplace.e[i][j]*(dp[i+1][j]-dp[i][j]);
                    f.fy[i][j]-=laplace.n[i][j]*(dp[i][j+1]-dp[i][j]);
                    f.p[i][j]+=dp[i][j];
                    delta.u[i][j]=(pass?increment.u[i][j]:0.)-grad.u[i][j]/a.p[i][j];
                    delta.v[i][j]=(pass?increment.v[i][j]:0.)-grad.v[i][j]/a.pv[i][j];
                    f.u[i][j]+=delta.u[i][j];
                    f.v[i][j]+=delta.v[i][j];
                }
            }
            // PISO propagates cell increments through neighboring momentum rows.
            if(pass+1<c.correctors && theta) {
                b.exchange(delta.u);
                b.exchange(delta.v);
                for(int i=1;i<=b.nx;i++)
                    for(int j=1;j<=b.ny;j++) {
                        increment.u[i][j]=a.neighbors(delta.u,i,j)/a.p[i][j];
                        increment.v[i][j]=a.neighbors(delta.v,i,j)/a.pv[i][j];
                    }
            }
        }
        b.exchange(f.fx);
        b.exchange(f.fy);
        if(theta) transport(b,c,f,a,source,force);
        gradient(b,c,f.p,grad.u,grad.v);

        // Test the corrected time-discrete momentum and face change globally.
        for(int i=1;i<=b.nx;i++) {
            for(int j=1;j<=b.ny;j++) {
                double ru=mass*(f.u[i][j]-old.u[i][j])-known.u[i][j]-theta*force.u[i][j]+grad.u[i][j];
                double rv=mass*(f.v[i][j]-old.v[i][j])-known.v[i][j]-theta*force.v[i][j]+grad.v[i][j];
                if(!std::isfinite(ru+rv+outflow(f,i,j))) throw std::runtime_error("Invalid stage state");
                local[0]=std::max(local[0],std::abs(ru)/(mass*speed));
                local[1]=std::max(local[1],std::abs(rv)/(mass*speed));
                local[3]=std::max(local[3],std::abs(outflow(f,i,j))/(c.rho*volume*speed));
                local[4]=std::max({local[4],std::abs(f.fx[i][j]-previous.u[i][j])/(c.rho*speed*c.dy),
                                  std::abs(f.fy[i][j]-previous.v[i][j])/(c.rho*speed*c.dx)});
            }
        }
        local[2]/=c.rho*volume*speed;
        MPI_Allreduce(local,global,5,MPI_DOUBLE,MPI_MAX,b.comm);
        std::copy(global,global+4,report);
        if(global[3]>c.tol) {
            if(!b.rank) std::cerr<<"PISO corrected divergence="<<global[3]
                                 <<" tolerance="<<c.tol<<" PCG iterations="<<cg<<std::endl;
            throw std::runtime_error("Corrected divergence above tolerance");
        }
        // Test the full update before damping so relaxation cannot mask a defect.
        double current=std::max({global[0],global[1],global[4]});
        if(!theta || current<c.inner_tol) return outer;
        if(!b.rank && outer==c.max_outer)
            std::cerr<<"PISO convergence failure: u="<<global[0]<<"  v="<<global[1]
                     <<"  flux change="<<global[4]<<"  tolerance="<<c.inner_tol<<std::endl;
        if(prior && current>=.8*defect) {
            // Average two projected states. Shared fluxes retain continuity
            // and the accepted previous physical time level remains fixed.
            for(int i=1;i<=b.nx;i++)
                for(int j=1;j<=b.ny;j++) {
                    f.u[i][j]=.5*(prior->u[i][j]+f.u[i][j]);
                    f.v[i][j]=.5*(prior->v[i][j]+f.v[i][j]);
                    f.p[i][j]=.5*(prior->p[i][j]+f.p[i][j]);
                    f.fx[i][j]=.5*(previous.u[i][j]+f.fx[i][j]);
                    f.fy[i][j]=.5*(previous.v[i][j]+f.fy[i][j]);
                }
            b.exchange(f.fx);
            b.exchange(f.fy);
        }
        defect=current;
    }
    throw std::runtime_error("PISO failed to settle. Reduce dt or increase max_outer.");
}
} // Local stage operations

bool advance(const Block& b,const Case& input,Flow& f) {
    using namespace fv;
    Case c=input;
    c.alpha=1.;  // Physical mass provides the predictor diagonal
    std::unique_ptr<Poisson> poisson;
    if(c.preconditioner==Case::Cosine) poisson=std::make_unique<Poisson>(b,c.nx,c.ny,c.dx,c.dy);
    Flow old(b);
    Pair source(b),force(b),known(b),history(b);
    Momentum a(b);
    std::ofstream table;
    double start=MPI_Wtime();
    if(b.rank==0) {
        table.open("history.csv");
        table.exceptions(std::ios::badbit|std::ios::failbit);
        table<<"step,time_s,cfl,outer,u,v,predicted_div,corrected_div,cg,step_wall_s,run_wall_s\n"
             <<std::setprecision(16);
    }
    double theta=c.method=="backward_euler"?1.:(c.method=="crank_nicolson"?.5:0.);
    for(int step=1;step<=c.steps;step++) {
        double begin=MPI_Wtime();
        courant(b,c,f);
        // Keep the old state independent of the rarray reference-counted buffers.
        for(int i=1;i<=b.nx;i++) {
            for(int j=1;j<=b.ny;j++) {
                old.u[i][j]=f.u[i][j];
                old.v[i][j]=f.v[i][j];
                old.fx[i][j]=f.fx[i][j];
                old.fy[i][j]=f.fy[i][j];
            }
        }
        double errors[4]={};
        int cg=0, passes=0;
        if(theta!=1.) transport(b,c,f,a,source,force);
        if(c.method=="rk2") {
            // Midpoint RK2 evaluates transport at a projected half step.
            passes=stage(b,c,f,old,force,c.dt/2,0.,poisson.get(),errors,cg);
            courant(b,c,f);
            transport(b,c,f,a,source,force);
        }
        for(int i=1;i<=b.nx;i++) {
            for(int j=1;j<=b.ny;j++) {
                // Euler starts AB2 before a second transport sample exists.
                if(c.method=="ab2" && step>1) {
                    known.u[i][j]=1.5*force.u[i][j]-.5*history.u[i][j];
                    known.v[i][j]=1.5*force.v[i][j]-.5*history.v[i][j];
                } else {
                    known.u[i][j]=(1-theta)*force.u[i][j];
                    known.v[i][j]=(1-theta)*force.v[i][j];
                }
                history.u[i][j]=force.u[i][j];
                history.v[i][j]=force.v[i][j];
            }
        }
        passes+=stage(b,c,f,old,known,c.dt,theta,poisson.get(),errors,cg);
        double cfl=courant(b,c,f);

        // Only completed steps produce snapshot folders. The runner assembles VTI.
        if(step%c.save_interval==0 && step<c.steps) {
            std::string directory="step_"+std::to_string(step);
            if(b.rank==0) std::filesystem::create_directory(directory);
            MPI_Barrier(b.comm);
            save_block(b,c,f,directory+"/");
        }
        // Synchronize after any scheduled worker writes before measuring the step.
        if(step%c.save_interval==0 && step<c.steps) MPI_Barrier(b.comm);
        if(b.rank==0) {
            double end=MPI_Wtime();
            // Rank zero records local calendar time alongside physical and elapsed seconds.
            std::time_t now=std::time(nullptr);
            table<<step<<','<<step*c.dt<<','<<cfl<<','<<passes;
            for(double value:errors) table<<','<<value;
            table<<','<<cg<<','<<end-begin<<','<<end-start<<std::endl;
            std::cout<<"\n"<<std::string(80,'-')<<"\nTime step "<<step<<" / "<<c.steps
                     <<"\n    Local time               = "<<std::put_time(std::localtime(&now),"%Y-%m-%d %H:%M:%S %Z")
                     <<"\n    Current physical time    = "<<step*c.dt<<" / "<<c.steps*c.dt<<" s"
                     <<"\n    Timestep size            = "<<c.dt<<" s"
                     <<"\n    CFL                      = "<<cfl
                     <<"\n    Outer passes             = "<<passes
                     <<"\n    PCG iterations (total)   = "<<cg<<"\n\n"
                     <<std::scientific<<std::setprecision(5)
                     <<"    u momentum residual      = "<<errors[0]
                     <<"\n    v momentum residual      = "<<errors[1]
                     <<"\n    Continuity before        = "<<errors[2]<<"\n\n"
                     <<std::defaultfloat<<std::setprecision(8)
                     <<"    Step wall time           = "<<end-begin<<" s"
                     <<"\n    Total run wall time      = "<<end-start<<" s\n"
                     <<std::string(80,'-')<<std::endl;
        }
    }
    return true;
}
