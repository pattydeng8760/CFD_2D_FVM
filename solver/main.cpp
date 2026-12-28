/// @file main.cpp
/// @brief Native entry point for the MPI solver launched by the case runner.
#include "finite_volume.h"
#include "time_stepping.h"
#include <iostream>
#include <fstream>

/// @brief Initialize local flow and the prescribed west boundary flux.
/// @param b,c Cartesian partition and validated inputs.
/// @param f Owned state with one cell of halo on each side.
static void initialize(const Block& b,const Case& c,Flow& f) {
    f.p.fill(c.p0-c.outlet);
    // Prescribed mass flow per unit depth above the step. Start with
    // equal total throughflow on every vertical section for PISO history.
    if(!c.mask.empty()) {
        // A suddenly imposed inlet. Projection establishes the outlet flux.
        if(!b.i0)
            for(int j=1;j<=b.ny;j++) f.fx[0][j]=c.rho*c.dy*c.inlet;
    }
    else if(c.sx) {
        for(int i=0;i<=b.nx;i++)
            for(int j=1;j<=b.ny;j++) {
                int y=b.j0+j;
                // Extend the inlet jet above a quiescent lower layer.
                double speed=y>c.sy?c.inlet:0.;
                f.fx[i][j]=c.rho*c.dy*speed;
                if(i>0) f.u[i][j]=speed;
            }
    }
}

/// @brief Transfer a half-resolution steady iterate to its four children.
/// @param b,c Fine block and physical case. All block edges align on both grids.
/// @param f Output state on the original mesh, with conservative face flows.
static void coarse_start(const Block& b,const Case& c,Flow& f) {
    Case coarse=c;
    coarse.nx/=2;
    coarse.ny/=2;
    coarse.sx/=2;
    coarse.sy/=2;
    coarse.dx*=2;
    coarse.dy*=2;
    coarse.max_iter=c.startup;
    coarse.coarse_grid=true;
    // A parent is fluid if any of its four children is fluid. This keeps
    // every original fluid path connected and prevents trapped pressure modes.
    if(!c.mask.empty()) {
        coarse.mask.assign(coarse.nx*coarse.ny,0);
        for(int i=0;i<coarse.nx;i++)
            for(int j=0;j<coarse.ny;j++) {
                int x=2*i+1,y=2*j+1;
                coarse.mask[i*coarse.ny+j]=c.solid(x,y) && c.solid(x+1,y)
                                          && c.solid(x,y+1) && c.solid(x+1,y+1);
            }
        if(std::none_of(coarse.mask.begin(),coarse.mask.end(),[](unsigned char v){return v!=0;})) {
            if(!b.rank) std::cout<<"Coarse grid loses the obstacle. Starting directly on the fine grid."<<std::endl;
            return;
        }
    }
    Block parent(coarse.nx,coarse.ny,c.bx,c.by);
    Flow flow(parent);
    initialize(parent,coarse,flow);
    if(!b.rank) std::cout<<"Coarse initialization "<<coarse.nx<<" x "<<coarse.ny<<std::endl;
    bool settled=solve(parent,coarse,flow);
    if(!b.rank) std::cout<<"Fine grid startup from "<<(settled?"converged":"partial")
                         <<" coarse solution"<<std::endl;

    // Constant cell interpolation preserves no-slip solid values. Split each
    // external flux in half and interpolate the two interior faces. Each child
    // then inherits one quarter of its parent's integrated mass imbalance.
    parent.exchange(flow.fx);
    parent.exchange(flow.fy);
    for(int i=1;i<=b.nx;i++) {
        for(int j=1;j<=b.ny;j++) {
            int x=b.i0+i,y=b.j0+j;
            if(c.solid(x,y)) continue;
            int I=(i+1)/2,J=(j+1)/2;
            f.u[i][j]=flow.u[I][J];
            f.v[i][j]=flow.v[I][J];
            f.p[i][j]=flow.p[I][J];
            // Restore impermeability wherever a wall cuts a fluid parent.
            // The first fine-grid pressure solve removes the transfer defect.
            if(c.solid(x+1,y)) f.fx[i][j]=0.;
            else f.fx[i][j]=i%2 ? .25*(flow.fx[I-1][J]+flow.fx[I][J]) : .5*flow.fx[I][J];
            if(c.solid(x,y+1)) f.fy[i][j]=0.;
            else f.fy[i][j]=j%2 ? .25*(flow.fy[I][J-1]+flow.fy[I][J]) : .5*flow.fy[I][J];
        }
    }
    for(Field* field:{&f.fx,&f.fy,&f.u,&f.v}) b.exchange(*field);
}

/// @param argc Argument count including the executable.
/// @param argv Ordered mesh, fluid, wall, iteration and scheme controls.
/// @return Zero on normal completion. MPI aborts on numerical or input failure.
int main(int argc, char** argv) {
    MPI_Init(&argc,&argv);
    try {
        if(argc!=23 && argc!=24 && argc!=33 && argc!=37 && argc!=41 && argc!=45) throw std::invalid_argument("Launch with python run_cfd.py case.toml");
        Case c{std::stoi(argv[1]),std::stoi(argv[2]),std::stoi(argv[3]),std::stoi(argv[4]),
               std::stod(argv[5]),std::stod(argv[6]),std::stod(argv[7]),std::stod(argv[8]),
               std::stod(argv[9]),std::stod(argv[10]),std::stod(argv[11]),std::stod(argv[12]),
               std::stod(argv[13]),std::stod(argv[14]),std::stod(argv[15]),std::stod(argv[16]),
               std::stod(argv[17]),std::stoi(argv[18]),std::stoi(argv[19]),std::stoi(argv[20]),
               std::stoi(argv[21]),std::stoi(argv[22]),argc>=24?std::stoi(argv[23]):1};
        if(argc>=33) {
            c.simplec=std::stoi(argv[24]);
            c.steps=std::stoi(argv[25]);
            c.correctors=std::stoi(argv[26]);
            c.max_outer=std::stoi(argv[27]);
            c.save_interval=std::stoi(argv[28]);
            c.dt=std::stod(argv[29]);
            c.cfl_limit=std::stod(argv[30]);
            c.inner_tol=std::stod(argv[31]);
            c.method=argv[32];
        }
        if(argc>=37) {
            c.sx=std::stoi(argv[33]);
            c.sy=std::stoi(argv[34]);
            c.inlet=std::stod(argv[35]);
            c.outlet=std::stod(argv[36]);
        }
        if(argc>=41) {
            c.adaptive=std::stoi(argv[37]);
            c.pseudo_cfl=std::stod(argv[38]);
            c.pseudo_max=std::stod(argv[39]);
            c.startup=std::stoi(argv[40]);
        }
        if(argc==45) {
            c.slip_w=std::stod(argv[41]);
            c.slip_e=std::stod(argv[42]);
            c.slip_s=std::stod(argv[43]);
            c.slip_n=std::stod(argv[44]);
        }
        Block b(c.nx,c.ny,c.bx,c.by);
        // Read once and share the same cell classification on every rank,
        // including second upstream samples for deferred convection.
        if(c.inlet>0. && !c.sx) {
            c.mask.resize(c.nx*c.ny);
            if(!b.rank) {
                std::ifstream file("solid.bin",std::ios::binary);
                if(!file.read(reinterpret_cast<char*>(c.mask.data()),c.mask.size())
                   || file.peek()!=EOF)
                    throw std::runtime_error("Missing or incorrectly sized image mask");
            }
            MPI_Bcast(c.mask.data(),c.nx*c.ny,MPI_UNSIGNED_CHAR,0,b.comm);
        }
        Flow f(b);
        initialize(b,c,f);
        if(c.startup) coarse_start(b,c,f);
        bool converged=c.steps ? advance(b,c,f) : solve(b,c,f);
        save_block(b,c,f);
        MPI_Barrier(b.comm);  // Finish all rank files before announcing success.
        if(b.rank==0) std::cout << (c.steps?"Time integration complete":converged?"Converged":"Iteration limit reached (unconverged)") << std::endl;
    } catch(const std::exception& error) {
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD,&rank);
        std::cerr << "Rank " << rank << ": " << error.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD,1);
    }
    MPI_Finalize();
    return 0;
}
