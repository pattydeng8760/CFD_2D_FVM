/// @file poisson.cpp
/// @brief Distributed cosine preconditioner for uniform rectangular closed domains.
#include "poisson.h"
#include <numeric>

CosineLines::CosineLines(const Block& b,int axis,int cells):
    length(cells),lines(axis==0?b.ny:b.nx),roots(2*cells),phase(cells),
    input(2*cells),output(2*cells) {
    int keep[2]={axis==0,axis==1};
    MPI_Cart_sub(b.comm,keep,&strip);
    MPI_Comm_size(strip,&processes);
    MPI_Comm_rank(strip,&rank);

    // Divide transverse lines among strip participants. Some can own zero lines.
    owned=lines/processes+(rank<lines%processes);
    int width=axis==0?b.nx:b.ny;
    int displacement=0, start=0;
    for(int k=0;k<processes;k++) {
        int columns=length/processes+(k<length%processes);
        send.push_back(width*(lines/processes+(k<lines%processes)));
        receive.push_back(columns*owned);
        offset.push_back(displacement);
        position.push_back(start);
        displacement+=send.back();
        start+=receive.back();
    }
    packed.resize(width*lines);
    full.resize(std::max(1,start));
    const double pi=std::acos(-1.);
    for(int k=0;k<2*length;k++) roots[k]=std::polar(1.,-pi*k/length);
    for(int k=0;k<length;k++) phase[k]=std::polar(1.,-pi*k/(2*length));
}

CosineLines::~CosineLines() {
    MPI_Comm_free(&strip);
}

void CosineLines::fft(const Complex* src,Complex* dst,int count,int stride) {
    if(count==1) {
        dst[0]=*src;
        return;
    }
    // Factor the line into smaller transforms. Prime leaves use direct summation.
    int radix=2;
    while(radix*radix<=count && count%radix) ++radix;
    if(count%radix) radix=count;
    int size=count/radix;
    for(int j=0;j<radix;j++)
        fft(src+j*stride,dst+j*size,size,stride*radix);

    // Recombine each group without overwriting its unread values.
    std::vector<Complex> tmp(radix);
    for(int k=0;k<size;k++) {
        for(int j=0;j<radix;j++) {
            int mode=k+j*size;
            Complex sum=dst[k];
            for(int t=1;t<radix;t++)
                sum+=dst[k+t*size]*roots[(1LL*t*mode%count)*stride];
            tmp[j]=sum;
        }
        for(int j=0;j<radix;j++) dst[k+j*size]=tmp[j];
    }
}

void CosineLines::transform(std::vector<double>& data,int axis,bool inverse) {
    int width=packed.size()/lines;
    for(int j=0;j<lines;j++)
        for(int i=0;i<width;i++)
            packed[j*width+i]=data[axis==0?i*lines+j:j*width+i];

    // Transpose blocks into complete lines within one process row or column.
    MPI_Alltoallv(packed.data(),send.data(),offset.data(),MPI_DOUBLE,
                  full.data(),receive.data(),position.data(),MPI_DOUBLE,strip);
    for(int j=0;j<owned;j++) {
        int index=0;
        for(int k=0;k<processes;k++) {
            int span=receive[k]/owned;
            for(int i=0;i<span;i++) input[index++]=full[position[k]+j*span+i];
        }

        // Even reflection around both wall faces gives the Neumann basis.
        if(!inverse) {
            for(int k=0;k<length;k++) input[2*length-1-k]=input[k];
            fft(input.data(),output.data(),2*length,1);
            for(int k=0;k<length;k++) output[k]=.5*(output[k]*phase[k]).real();
        } else {
            // Conjugate the Fourier coefficients to reuse the forward transform.
            input[0]*=2.;
            input[length]=0.;
            for(int k=1;k<length;k++) {
                input[k]*=2.*phase[k];
                input[2*length-k]=std::conj(input[k]);
            }
            fft(input.data(),output.data(),2*length,1);
            for(int k=0;k<length;k++) output[k]/=2.*length;
        }
        index=0;
        for(int k=0;k<processes;k++) {
            int span=receive[k]/owned;
            for(int i=0;i<span;i++) full[position[k]+j*span+i]=output[index++].real();
        }
    }
    // Restore the original Cartesian ownership before applying the other axis.
    MPI_Alltoallv(full.data(),receive.data(),position.data(),MPI_DOUBLE,
                  packed.data(),send.data(),offset.data(),MPI_DOUBLE,strip);
    for(int j=0;j<lines;j++)
        for(int i=0;i<width;i++)
            data[axis==0?i*lines+j:j*width+i]=packed[j*width+i];
}

Poisson::Poisson(const Block& block,int nx,int ny,double dx,double dy):
    b(block),x(b,0,nx),y(b,1,ny),values(b.nx*b.ny),inverse(values.size()) {
    // Eigenvalues of the integrated negative Laplacian on a cell-centered mesh.
    const double half_pi=.5*std::acos(-1.);
    for(int i=0;i<b.nx;i++) {
        for(int j=0;j<b.ny;j++) {
            double sx=std::sin(half_pi*(b.i0+i)/nx);
            double sy=std::sin(half_pi*(b.j0+j)/ny);
            double lambda=4*(dy/dx*sx*sx+dx/dy*sy*sy);
            inverse[i*b.ny+j]=lambda>0 ? 1./lambda : 0.;  // Remove constant mode
        }
    }
}

void Poisson::apply(const Field& r,Field& z) {
    for(int i=1;i<=b.nx;i++)
        for(int j=1;j<=b.ny;j++) values[(i-1)*b.ny+j-1]=r[i][j];
    x.transform(values,0,false);
    y.transform(values,1,false);
    for(size_t k=0;k<values.size();k++) values[k]*=inverse[k];
    y.transform(values,1,true);
    x.transform(values,0,true);
    for(int i=1;i<=b.nx;i++)
        for(int j=1;j<=b.ny;j++) z[i][j]=values[(i-1)*b.ny+j-1];
}
