// Shared by NVRTC and glslc. Layout is fixed by gui_graph.py.
// Each input is an arena offset or -(weight offset + 1), in floats.
#ifdef __CUDACC__
#define GUI_WEIGHT(j) (fp16w ? h2f(((const u16*)weights)[j]) : weights[j])
#define GUI_READ(base,j) ((base)<0 ? GUI_WEIGHT((j)-(base)-1) : arena[(base)+(j)])
#define GUI_WRITE(j,v) arena[dst+(j)]=(v)
#define GUI_P(j) params[(j)]
#define GUI_EXP expf
#define GUI_SQRT sqrtf
#define GUI_MAX fmaxf
#define GUI_MIN fminf
template<bool batched>
__device__ __forceinline__ void gui_execute(float *arena,const float *weights,const int *params,unsigned stride) {
    int sample_id=batched ? int(blockIdx.y) : 0;
    int shift=sample_id*int(stride);
    arena+=shift;
    __shared__ float partial[256];
    __shared__ int winner[256];
#define GUI_SYNC() __syncthreads()
    int i=int(blockIdx.x*blockDim.x+threadIdx.x);
#else
#define GUI_WEIGHT(j) (GUI_FP16 ? float(uint16BitsToHalf(U16(uint64_t(pc.weights)).v[j])) : uintBitsToFloat(pc.weights.v[j]))
#define GUI_READ(base,j) ((base)<0 ? GUI_WEIGHT((j)-(base)-1) : pc.arena.v[shift+(base)+(j)])
#define GUI_WRITE(j,val) pc.arena.v[shift+dst+(j)]=(val)
#define GUI_P(j) int(pc.params.v[(j)])
#define GUI_EXP exp
#define GUI_SQRT sqrt
#define GUI_MAX max
#define GUI_MIN min
shared float partial[256];
shared int winner[256];
#define GUI_SYNC() barrier()
void main() {
    int sample_id=GUI_BATCH ? int(gl_WorkGroupID.y) : 0;
    int shift=sample_id*int(pc.stride);
    int i=int(gl_GlobalInvocationID.x);
#endif
    bool fp16w=(GUI_P(0)&256)!=0;
    int op=GUI_P(0)&255, n=GUI_P(1), dst=GUI_P(2);
    int src=GUI_P(3), bsrc=GUI_P(4), bias=GUI_P(5);
    if((GUI_P(0)&1024)!=0) src+=sample_id*46080-shift;
#define X(j) GUI_READ(src,(j))
#define B(j) GUI_READ(bsrc,(j))
#define D(j) GUI_P(6+(j))
    int a=D(0), b=D(1), c=D(2), d=D(3), e=D(4), f=D(5);
    // One workgroup per OCR token, reducing across the 18k character alphabet.
    if(op==17 && a>1024) {
        // The final softmax has a dedicated output region in the first arena.
        dst+=sample_id*n*2-shift;
        int lane=i%256, start=i/256*a;
        float m=-3.4e38f;
        int best=lane;
        for(int j=lane;j<a;j+=256) {
            float v=X(start+j);
            if(v>m) { m=v; best=j; }
        }
        winner[lane]=best;
        partial[lane]=m;
        GUI_SYNC();
        for(int step=128;step>0;step/=2) {
            if(lane<step) {
                int other=lane+step;
                if(partial[other]>partial[lane] ||
                   (partial[other]==partial[lane] && winner[other]<winner[lane])) {
                    partial[lane]=partial[other];
                    winner[lane]=winner[other];
                }
            }
            GUI_SYNC();
        }
        m=partial[0];
        GUI_SYNC();
        float sum=0.0f;
        for(int j=lane;j<a;j+=256) sum+=GUI_EXP(X(start+j)-m);
        partial[lane]=sum;
        GUI_SYNC();
        for(int step=128;step>0;step/=2) {
            if(lane<step) partial[lane]+=partial[lane+step];
            GUI_SYNC();
        }
        if(lane==0) {
            GUI_WRITE((i/256)*2,float(winner[0]));
            GUI_WRITE((i/256)*2+1,1.0f/partial[0]);
        }
        return;
    }
    if(i>=n) return;
    // Reuse one input activation for eight output channels.
    if(op==1 && d%8==0) {
        if(i>=n/8) return;
        int plane=e*f, oc=i/plane*8, pos=i%plane;
        int kh=D(6), kw=D(7), taps=kh*kw;
        float accum[8];
        for(int r=0;r<8;r++) accum[r]=GUI_READ(bias,oc+r);
        for(int ry=0;ry<kh;ry++) {
            int y=pos/f*D(8)+ry-D(10);
            if(y<0 || y>=b) continue;
            for(int rx=0;rx<kw;rx++) {
                int x=pos%f*D(9)+rx-D(11);
                if(x<0 || x>=c) continue;
                for(int k=0;k<a;k++) {
                    float u=X(k*b*c+y*c+x);
                    int tap=(oc*a+k)*taps+ry*kw+rx;
                    for(int r=0;r<8;r++) accum[r]+=u*B(tap+r*a*taps);
                }
            }
        }
        for(int r=0;r<8;r++) { GUI_WRITE((oc+r)*plane+pos,accum[r]); }
        return;
    }
    float z=0.0f;
    if(op<=3) {
        // NCHW convolution. a,b,c = C,H,W; d,e,f = output C,H,W.
        int oc=i/(e*f), oy=i/f%e, ox=i%f;
        int kh=D(6), kw=D(7), sy=D(8), sx=D(9);
        z=GUI_READ(bias,oc);
        if(op==3) {
            int pos=(oy/2)*c+ox/2, tap=(oy%2)*2+ox%2;
            for(int k=0;k<a;k++) z+=X(k*b*c+pos)*B((k*d+oc)*4+tap);
        } else if(kh==1 && kw==1 && sy==1 && sx==1 && op==1) {
            int pos=i%(b*c);
            for(int k=0;k<a;k++) z+=X(k*b*c+pos)*B(oc*a+k);
        } else {
            int channels=op==2 ? 1 : a;
            for(int ry=0;ry<kh;ry++) {
                int y=oy*sy+ry-D(10);
                if(y<0 || y>=b) continue;
                for(int rx=0;rx<kw;rx++) {
                    int x=ox*sx+rx-D(11);
                    if(x<0 || x>=c) continue;
                    int pos=y*c+x+(op==2 ? oc*b*c : 0);
                    int tap=oc*channels*kh*kw+ry*kw+rx;
                    for(int k=0;k<channels;k++) z+=X(k*b*c+pos)*B(tap+k*kh*kw);
                }
            }
        }
    } else if(op<=7) {
        float u=X((i/b)%a), v=B((i/d)%c);
        z=op==4 ? u+v : op==5 ? u-v : op==6 ? u*v : u/v;
    } else if(op<=13) {
        float u=X(i);
        if(op==8) z=1.0f/(1.0f+GUI_EXP(-u));
        if(op==9 || op==10) {
            z=GUI_MIN(1.0f,GUI_MAX(0.0f,u*(a==1 ? 0.2f : 1.0f/6.0f)+0.5f));
            if(op==10) z*=u;
        }
        if(op==11) z=GUI_MAX(u,0.0f);
        if(op==12) z=GUI_SQRT(u);
        if(op==13) z=u*u;
    } else if(op==14) {
        if(a<b) { GUI_WRITE(i/a*b+i%a+c,X(i)); return; }
        z=X(i/b*a+i%b+c);
    } else if(op==15) {
        int j=i, pos=0;
        for(int k=a-1;k>=0;k--) {
            pos+=j%D(1+k)*D(1+a+k);
            j/=D(1+k);
        }
        z=X(pos);
    } else if(op==16) {
        int col=i%c, row=i/c, off=row/a*b*c+col;
        if(d!=0) z=GUI_READ(bias,col);
        for(int k=0;k<b;k++) z+=X(row*b+k)*B(off+k*c);
    } else if(op==17 || op==18) {
        int pos=i/b*a*b+i%b;
        if(op==17) {
            float m=-3.4e38f;
            for(int j=0;j<a;j++) m=GUI_MAX(m,X(pos+j*b));
            for(int j=0;j<a;j++) z+=GUI_EXP(X(pos+j*b)-m);
            for(int j=0;j<a;j++) { GUI_WRITE(pos+j*b,GUI_EXP(X(pos+j*b)-m)/z); }
            return;
        }
        for(int j=0;j<a;j++) z+=X(pos+j*b);
        z/=float(a);
    } else if(op==19) {
        z=X(i/(c*d)*a*b+(i/d%c/e)*b+i%d/f);
    } else {
        z=op==20 ? -3.4e38f : 0.0f;
        for(int ry=0;ry<e;ry++) for(int rx=0;rx<f;rx++) {
            int y=i/d%c*D(6)+ry-D(8), x=i%d*D(7)+rx-D(9);
            if(y>=0 && y<a && x>=0 && x<b) {
                float v=X(i/(c*d)*a*b+y*b+x);
                z=op==20 ? GUI_MAX(z,v) : z+v;
            }
        }
        if(op==21) z/=float(e*f);
    }
    GUI_WRITE(i,z);
}
#ifdef __CUDACC__
extern "C" __global__ void gui_ops(float *arena,const float *weights,const int *params,unsigned stride) {
    gui_execute<true>(arena,weights,params,stride);
}
extern "C" __global__ void gui_single(float *arena,const float *weights,const int *params) {
    gui_execute<false>(arena,weights,params,0);
}
// Keep MMA registers out of the generic kernel, including the OCR hot path.
extern "C" __global__ void gui_pointwise(float *arena,const float *weights,const int *params) {
    int i=int(blockIdx.x*blockDim.x+threadIdx.x);
    if(i>=params[1]/8) return;
    int dst=params[2],src=params[3],bsrc=params[4],bias=params[5];
    int a=D(0),b=D(1),c=D(2);
    const bool fp16w=true;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && !MMA_FMA
    // One warp computes 16 output channels by 16 pixels of a 1x1 convolution.
    // A second MMA on the activation residual reduces FP16 rounding error.
    {
        int plane=D(4)*D(5), tile=i/32, lane=i%32, row=lane/4, pair=lane%4*2;
        int taps=D(6)*D(7);
        int oc=tile/(plane/16)*16, pos=tile%(plane/16)*16;
        const u16 *w=((const u16*)weights)+(-1-bsrc);
        float acc[2][4]={{0}};
        for(int tap=0;tap<taps;tap++) {
        int pixels[2];
        for(int t=0;t<2;t++) {
            int p=pos+row+t*8;
            int y=p/D(5)*D(8)+tap/D(7)-D(10);
            int x=p%D(5)*D(9)+tap%D(7)-D(11);
            pixels[t]=(y>=0 && x>=0 && y<b && x<c) ? y*c+x : -1;
        }
        for(int k=0;k<a;k+=16) {
            u32 wa[4];
            #pragma unroll
            for(int j=0;j<4;j++) {
                int off=((oc+row+8*(j%2))*a+k+pair+8*(j/2))*taps+tap;
                wa[j]=u32(w[off])|(u32(w[off+taps])<<16);
            }
            #pragma unroll
            for(int t=0;t<2;t++) {
                u32 hi[2],lo[2];
                #pragma unroll
                for(int j=0;j<2;j++) {
                    int off=(k+pair+j*8)*b*c+pixels[t];
                    float u=pixels[t]<0 ? 0.0f : X(off),v=pixels[t]<0 ? 0.0f : X(off+b*c);
                    hi[j]=h2pack(u,v);
                    lo[j]=h2pack(u-h2f(f2h(u)),v-h2f(f2h(v)));
                }
                mma16816(acc[t],wa[0],wa[1],wa[2],wa[3],hi[0],hi[1]);
                mma16816(acc[t],wa[0],wa[1],wa[2],wa[3],lo[0],lo[1]);
            }
        }
        }
        for(int t=0;t<2;t++) for(int j=0;j<4;j++) {
            int channel=oc+row+8*(j/2);
            GUI_WRITE(channel*plane+pos+t*8+pair+j%2,acc[t][j]+GUI_READ(bias,channel));
        }
        return;
    }
#else
    int plane=D(4)*D(5), pos=i%plane, oc=i/plane*8;
    for(int j=0;j<8;j++) {
        float sum=GUI_READ(bias,oc+j);
        for(int tap=0;tap<D(6)*D(7);tap++) {
            int y=pos/D(5)*D(8)+tap/D(7)-D(10), x=pos%D(5)*D(9)+tap%D(7)-D(11);
            if(y>=0 && x>=0 && y<b && x<c)
                for(int k=0;k<a;k++) sum+=X(k*b*c+y*c+x)*B(((oc+j)*a+k)*D(6)*D(7)+tap);
        }
        GUI_WRITE((oc+j)*plane+pos,sum);
    }
#endif

}
#endif
#undef X
#undef B
#undef D
