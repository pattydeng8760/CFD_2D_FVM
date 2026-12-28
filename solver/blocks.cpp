/// @file blocks.cpp
/// @brief Cartesian MPI ownership and nearest-neighbor transport.
#include "blocks.h"

Block::Block(int nx_global, int ny_global, int bx, int by) {
    int size;
    MPI_Comm_size(MPI_COMM_WORLD,&size);
    if (bx<1 || by<1 || bx>nx_global || by>ny_global || 1LL*bx*by!=size)
        throw std::invalid_argument("MPI size must equal the number of nonempty blocks");
    int dims[2]={bx,by}, periodic[2]={0,0}, coords[2];
    MPI_Cart_create(MPI_COMM_WORLD,2,dims,periodic,0,&comm);
    MPI_Comm_rank(comm,&rank);
    MPI_Cart_coords(comm,rank,2,coords);
    MPI_Cart_shift(comm,0,1,&west,&east);
    MPI_Cart_shift(comm,1,1,&south,&north);

    // Distribute remainder cells among the first blocks on each axis.
    i0=coords[0]*(nx_global/bx)+std::min(coords[0],nx_global%bx);
    j0=coords[1]*(ny_global/by)+std::min(coords[1],ny_global%by);
    nx=nx_global/bx+(coords[0]<nx_global%bx);
    ny=ny_global/by+(coords[1]<ny_global%by);
    MPI_Type_vector(nx,1,ny+2,MPI_DOUBLE,&line);  // Strided y-normal interface
    MPI_Type_commit(&line);
}

Block::Block(const Block& parent,int nx_local,int ny_local):
    rank(parent.rank),nx(nx_local),ny(ny_local),i0(0),j0(0),
    west(parent.west),east(parent.east),south(parent.south),north(parent.north) {
    // Coarse rows have a new pitch. Adjacent blocks share transverse grouping.
    MPI_Comm_dup(parent.comm,&comm);
    MPI_Type_vector(nx,1,ny+2,MPI_DOUBLE,&line);
    MPI_Type_commit(&line);
}

Block::~Block() {
    MPI_Type_free(&line);
    MPI_Comm_free(&comm);
}

Field Block::field() const {
    Field q(nx+2,ny+2);
    q.fill(0.);
    return q;
}

void Block::exchange(Field& q) const {
    // Exterior ghosts retain their prescribed values at MPI_PROC_NULL.
    MPI_Sendrecv(&q[nx][1],ny,MPI_DOUBLE,east,1,&q[0][1],ny,MPI_DOUBLE,west,1,comm,MPI_STATUS_IGNORE);
    MPI_Sendrecv(&q[1][1],ny,MPI_DOUBLE,west,2,&q[nx+1][1],ny,MPI_DOUBLE,east,2,comm,MPI_STATUS_IGNORE);
    MPI_Sendrecv(&q[1][ny],1,line,north,3,&q[1][0],1,line,south,3,comm,MPI_STATUS_IGNORE);
    MPI_Sendrecv(&q[1][1],1,line,south,4,&q[1][ny+1],1,line,north,4,comm,MPI_STATUS_IGNORE);
}

double Block::sum(double value) const {
    double total;
    MPI_Allreduce(&value,&total,1,MPI_DOUBLE,MPI_SUM,comm);
    return total;
}
