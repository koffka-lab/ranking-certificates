"""Local CUDA driver implementation. 128 threads per 32 x 64 FP32 product tile."""
import numpy as np, ctypes as c
PTX=r""".version 7.0
.target sm_75
.address_size 64
.visible .entry dense(.param .u64 A,.param .u64 B,.param .u64 C,.param .u32 K,.param .u32 N){
.reg .u64 pa,pb,pc,off,st,as,bs,ta<4>,tc<4>;
.reg .u32 blk,tx,n,k,row,col,i,j,t,nc;
.reg .pred again;
.reg .f32 a<4>,b<4>,v<16>;
ld.param.u64 pa,[A];
ld.param.u64 pb,[B];
ld.param.u64 pc,[C];
ld.param.u32 k,[K];
ld.param.u32 n,[N];
mov.u32 blk,%ctaid.x;
mov.u32 tx,%tid.x;
shr.u32 nc,n,6;
div.u32 row,blk,nc;
rem.u32 col,blk,nc;
shr.u32 i,tx,4;
and.b32 j,tx,15;
mad.lo.u32 row,row,32,i;
mad.lo.u32 col,col,64,j;
mul.lo.u32 t,row,k;
mul.wide.u32 off,t,4;
add.u64 pa,pa,off;
mul.wide.u32 off,col,4;
add.u64 pb,pb,off;
mad.lo.u32 t,row,n,col;
mul.wide.u32 off,t,4;
add.u64 pc,pc,off;
mul.wide.u32 st,n,4;
mul.wide.u32 as,k,32;
mul.wide.u32 bs,n,32;
mov.u64 ta0,pa;
mov.u64 tc0,pc;

add.u64 ta1,ta0,as;
add.u64 tc1,tc0,bs;
add.u64 ta2,ta1,as;
add.u64 tc2,tc1,bs;
add.u64 ta3,ta2,as;
add.u64 tc3,tc2,bs;
mov.f32 v0,0f00000000;
mov.f32 v1,0f00000000;
mov.f32 v2,0f00000000;
mov.f32 v3,0f00000000;
mov.f32 v4,0f00000000;
mov.f32 v5,0f00000000;
mov.f32 v6,0f00000000;
mov.f32 v7,0f00000000;
mov.f32 v8,0f00000000;
mov.f32 v9,0f00000000;
mov.f32 v10,0f00000000;
mov.f32 v11,0f00000000;
mov.f32 v12,0f00000000;
mov.f32 v13,0f00000000;
mov.f32 v14,0f00000000;
mov.f32 v15,0f00000000;
mov.u32 i,0;
ITER:
ld.global.f32 a0,[ta0];
ld.global.f32 b0,[pb+0];
ld.global.f32 a1,[ta1];
ld.global.f32 b1,[pb+64];
ld.global.f32 a2,[ta2];
ld.global.f32 b2,[pb+128];
ld.global.f32 a3,[ta3];
ld.global.f32 b3,[pb+192];
fma.rn.f32 v0,a0,b0,v0;
fma.rn.f32 v1,a0,b1,v1;
fma.rn.f32 v2,a0,b2,v2;
fma.rn.f32 v3,a0,b3,v3;
fma.rn.f32 v4,a1,b0,v4;
fma.rn.f32 v5,a1,b1,v5;
fma.rn.f32 v6,a1,b2,v6;
fma.rn.f32 v7,a1,b3,v7;
fma.rn.f32 v8,a2,b0,v8;
fma.rn.f32 v9,a2,b1,v9;
fma.rn.f32 v10,a2,b2,v10;
fma.rn.f32 v11,a2,b3,v11;
fma.rn.f32 v12,a3,b0,v12;
fma.rn.f32 v13,a3,b1,v13;
fma.rn.f32 v14,a3,b2,v14;
fma.rn.f32 v15,a3,b3,v15;
add.u64 ta0,ta0,4;
add.u64 ta1,ta1,4;
add.u64 ta2,ta2,4;
add.u64 ta3,ta3,4;
add.u64 pb,pb,st;
add.u32 i,i,1;
setp.lt.u32 again,i,k;
@again bra ITER;
st.global.f32 [tc0+0],v0;
st.global.f32 [tc0+64],v1;
st.global.f32 [tc0+128],v2;
st.global.f32 [tc0+192],v3;
st.global.f32 [tc1+0],v4;
st.global.f32 [tc1+64],v5;
st.global.f32 [tc1+128],v6;
st.global.f32 [tc1+192],v7;
st.global.f32 [tc2+0],v8;
st.global.f32 [tc2+64],v9;
st.global.f32 [tc2+128],v10;
st.global.f32 [tc2+192],v11;
st.global.f32 [tc3+0],v12;
st.global.f32 [tc3+64],v13;
st.global.f32 [tc3+128],v14;
st.global.f32 [tc3+192],v15;
ret;
}

.visible .entry rank_all(.param .u64 scores,.param .u64 ranks,.param .u32 N,.param .u32 total) {
.reg .u32 tid,block,thread,n,lim,col,row,j,rk,idx;
.reg .u64 inp,out,off;
.reg .f32 mine,other;
.reg .pred done,gt,eq,lt,addone;
ld.param.u64 inp,[scores];
ld.param.u64 out,[ranks];
ld.param.u32 n,[N];
ld.param.u32 lim,[total];
mov.u32 block,%ctaid.x;
mov.u32 thread,%tid.x;
mad.lo.u32 tid,block,128,thread;
setp.ge.u32 done,tid,lim;
@done ret;
div.u32 row,tid,n;
rem.u32 col,tid,n;
mul.wide.u32 off,tid,4;
add.u64 out,out,off;
add.u64 off,inp,off;
ld.global.f32 mine,[off];
mul.lo.u32 idx,row,n;
mul.wide.u32 off,idx,4;
add.u64 inp,inp,off;
mov.u32 rk,1;
mov.u32 j,0;
COMPARE:
ld.global.f32 other,[inp];
setp.gt.f32 gt,other,mine;
setp.eq.f32 eq,other,mine;
setp.lt.u32 lt,j,col;
and.pred eq,eq,lt;
or.pred addone,gt,eq;
@addone add.u32 rk,rk,1;
add.u32 j,j,1;
add.u64 inp,inp,4;
setp.lt.u32 lt,j,n;
@lt bra COMPARE;
st.global.u32 [out],rk;
ret;
}
"""
from pathlib import Path
PTX+="\n"+Path(__file__).with_name("double.ptx").read_text(encoding="utf-8-sig")
PTX+="\n"+Path(__file__).with_name("top.ptx").read_text(encoding="utf-8-sig")
def top(x):
    v=np.ascontiguousarray(x,np.float32)
    assert np.isfinite(v).all() and v.shape[-1]>=2
    r=np.empty((*v.shape[:-1],2),'i4')
    a,b=gpu(v),gpu(r.nbytes)
    try:
        run('topnom',r.size//2,a,b,u32(v.shape[-1]),u32(r.size//2))
        get(r,b)
    finally:free(a,b)
    return r
def mul(x,y):
    x=np.ascontiguousarray(x,np.float64)
    y=np.ascontiguousarray(y,np.float64)
    assert x.ndim==2 and y.ndim==2 and x.shape[1]==y.shape[0]
    r=np.empty((len(x),y.shape[1]),np.float64)
    a,b,c=gpu(x),gpu(y),gpu(r.nbytes)
    try:
        run('mat64',r.size,a,b,c,u32(x.shape[1]),u32(y.shape[1]),u32(r.size))
        get(r,c)
    finally:free(a,b,c)
    return r
u64=c.c_uint64
u32=c.c_uint32
vp=c.c_void_p
ptr=c.byref
drv=c.WinDLL("nvcuda.dll")
def call(fn,*args):
    rc=getattr(drv,fn)(*args)
    if rc:
        msg=c.c_char_p()
        drv.cuGetErrorString(rc,ptr(msg))
        raise RuntimeError((fn,rc,msg.value))
call('cuInit',0)
dev=c.c_int()
call('cuDeviceGet',ptr(dev),0)
buf=c.create_string_buffer(128)
call('cuDeviceGetName',buf,128,dev)
name=buf.value.decode()
version=c.c_int()
call('cuDriverGetVersion',ptr(version))
ctx=vp()
call('cuCtxCreate_v2',ptr(ctx),0,dev)
module=vp()
call('cuModuleLoadData',ptr(module),c.c_char_p(PTX.encode('ascii')))
launched={}
def run(kernel,n,*args):
    f=vp()
    call('cuModuleGetFunction',ptr(f),module,kernel.encode())
    params=(vp*len(args))(*[c.addressof(x) for x in args])
    call('cuLaunchKernel',f,(n+127)//128,1,1,128,1,1,0,None,params,None)
    call('cuCtxSynchronize')
    launched[kernel]=launched.get(kernel,0)+1
def gpu(x):
    p=u64()
    if isinstance(x,np.ndarray):
        assert x.flags.c_contiguous
        sz=x.nbytes
    else:sz=int(x)
    call('cuMemAlloc_v2',ptr(p),c.c_size_t(sz))
    if isinstance(x,np.ndarray):call('cuMemcpyHtoD_v2',p,vp(x.ctypes.data),c.c_size_t(sz))
    return p
def free(*args):
    for p in args:call('cuMemFree_v2',p)
def get(x,p):
    call('cuMemcpyDtoH_v2',vp(x.ctypes.data),p,c.c_size_t(x.nbytes))


def mm(x,w):
    shape=x.shape
    x=np.ascontiguousarray(x.reshape(-1,shape[-1]),np.float32)
    w=np.ascontiguousarray(w,np.float32)
    m,k=x.shape
    assert k==w.shape[0]
    n=w.shape[1]
    if m%32:x=np.pad(x,((0,(-m)%32),(0,0)))
    if n%64:w=np.pad(w,((0,0),(0,(-n)%64)))
    mm_,nn=x.shape[0],w.shape[1]
    y=np.empty((mm_,nn),np.float32)
    a,b,o=gpu(x),gpu(w),gpu(y.nbytes)
    try:
        run('dense',mm_*nn//16,a,b,o,u32(k),u32(nn))
        get(y,o)
    finally:free(a,b,o)
    return y[:m,:n].reshape((*shape[:-1],n))
def ranks(x):
    x=np.ascontiguousarray(x,np.float32)
    assert np.isfinite(x).all()
    r=np.empty_like(x,np.int32)
    a,o=gpu(x),gpu(r.nbytes)
    try:
        run('rank_all',x.size,a,o,u32(x.shape[-1]),u32(x.size))
        get(r,o)
    finally:free(a,o)
    expected=np.argsort(np.argsort(-x,axis=-1,kind='stable'),axis=-1)+1
    assert np.array_equal(expected,r)
    return r
def close():call('cuCtxDestroy_v2',ctx)
if __name__=='__main__':
    rng=np.random.default_rng(5)
    a=rng.standard_normal((329,384),dtype=np.float32)
    b=rng.standard_normal((384,80),dtype=np.float32)
    y=mm(a,b)
    print(name, np.max(abs(y-a@b)),ranks(y).shape,launched)
    close()
