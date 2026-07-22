"""Fused custom Metal shaders used by the PyTorch MPS backend."""

from functools import lru_cache

SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

inline uint offset3(uint i, uint j, uint k, uint ny) {
    return (i * ny + j) * 5 + k;
}

inline float dx_central(
        device const float* s, device const float* closure,
        device const float* interior, uint i, uint j, uint k,
        uint nx, uint ny, uint closure_rows, uint closure_width,
        uint radius, float inv_dx) {
    float value = 0.0f;
    if (i < closure_rows) {
        for (uint q = 0; q < closure_width; q++) {
            value += closure[i * closure_width + q] * s[offset3(q, j, k, ny)];
        }
    } else if (i >= nx - closure_rows) {
        uint row = nx - 1 - i;
        for (uint q = 0; q < closure_width; q++) {
            value -= closure[row * closure_width + q]
                   * s[offset3(nx - 1 - q, j, k, ny)];
        }
    } else {
        for (uint q = 0; q < 2 * radius + 1; q++) {
            value += interior[q] * s[offset3(i + q - radius, j, k, ny)];
        }
    }
    return value * inv_dx;
}

inline float dy_central(
        device const float* s, device const float* closure,
        device const float* interior, uint i, uint j, uint k,
        uint ny, uint closure_rows, uint closure_width,
        uint radius, float inv_dy) {
    float value = 0.0f;
    if (j < closure_rows) {
        for (uint q = 0; q < closure_width; q++) {
            value += closure[j * closure_width + q] * s[offset3(i, q, k, ny)];
        }
    } else if (j >= ny - closure_rows) {
        uint row = ny - 1 - j;
        for (uint q = 0; q < closure_width; q++) {
            value -= closure[row * closure_width + q]
                   * s[offset3(i, ny - 1 - q, k, ny)];
        }
    } else {
        for (uint q = 0; q < 2 * radius + 1; q++) {
            value += interior[q] * s[offset3(i, j + q - radius, k, ny)];
        }
    }
    return value * inv_dy;
}

inline void base_rate(device float* rate, device const float* state,
                      device const float* closure,
                      device const float* interior,
                      uint i, uint j, uint nx, uint ny,
                      uint closure_rows, uint closure_width, uint radius,
                      float inv_dx, float inv_dy,
                      float rho, float twomulam, float mu) {
    float lam = twomulam - 2.0f * mu;
    float vx_x = dx_central(state,closure,interior,i,j,0,nx,ny,
                            closure_rows,closure_width,radius,inv_dx);
    float vy_x = dx_central(state,closure,interior,i,j,1,nx,ny,
                            closure_rows,closure_width,radius,inv_dx);
    float sxx_x = dx_central(state,closure,interior,i,j,2,nx,ny,
                             closure_rows,closure_width,radius,inv_dx);
    float sxy_x = dx_central(state,closure,interior,i,j,4,nx,ny,
                             closure_rows,closure_width,radius,inv_dx);
    float vx_y = dy_central(state,closure,interior,i,j,0,ny,
                            closure_rows,closure_width,radius,inv_dy);
    float vy_y = dy_central(state,closure,interior,i,j,1,ny,
                            closure_rows,closure_width,radius,inv_dy);
    float syy_y = dy_central(state,closure,interior,i,j,3,ny,
                             closure_rows,closure_width,radius,inv_dy);
    float sxy_y = dy_central(state,closure,interior,i,j,4,ny,
                             closure_rows,closure_width,radius,inv_dy);
    uint o = offset3(i, j, 0, ny);
    rate[o + 0] = (sxx_x + sxy_y) / rho;
    rate[o + 1] = (sxy_x + syy_y) / rho;
    rate[o + 2] = twomulam * vx_x + lam * vy_y;
    rate[o + 3] = twomulam * vy_y + lam * vx_x;
    rate[o + 4] = mu * (vx_y + vy_x);
}

inline void boundary_x_left(device float* rate, device const float* state,
                            uint j, uint ny, float rho, float twomulam,
                            float mu, float inv_hx, float reflection) {
    float cp = sqrt(twomulam / rho);
    float cs = sqrt(mu / rho);
    float zp = rho * cp;
    float zs = rho * cs;
    float lam = twomulam - 2.0f * mu;
    uint o = offset3(0, j, 0, ny);
    float vx = state[o], vy = state[o+1], sxx = state[o+2], sxy = state[o+4];
    float sat_x = 0.5f * (zp*vx-sxx) - reflection*0.5f*(zp*vx+sxx);
    float sat_y = 0.5f * (zs*vy-sxy) - reflection*0.5f*(zs*vy+sxy);
    rate[o] -= inv_hx/rho*sat_x;
    rate[o+1] -= inv_hx/rho*sat_y;
    rate[o+2] += inv_hx*twomulam/zp*sat_x;
    rate[o+3] += inv_hx*lam/zp*sat_x;
    rate[o+4] += inv_hx*mu/zs*sat_y;
}

inline void boundary_x_right(device float* rate, device const float* state,
                             uint i, uint j, uint ny, float rho,
                             float twomulam, float mu, float inv_hx,
                             float reflection) {
    float cp = sqrt(twomulam / rho);
    float cs = sqrt(mu / rho);
    float zp = rho * cp;
    float zs = rho * cs;
    float lam = twomulam - 2.0f * mu;
    uint o = offset3(i, j, 0, ny);
    float vx = state[o], vy = state[o+1], sxx = state[o+2], sxy = state[o+4];
    float sat_x = 0.5f*(zp*vx+sxx) - reflection*0.5f*(zp*vx-sxx);
    float sat_y = 0.5f*(zs*vy+sxy) - reflection*0.5f*(zs*vy-sxy);
    rate[o] -= inv_hx/rho*sat_x;
    rate[o+1] -= inv_hx/rho*sat_y;
    rate[o+2] -= inv_hx*twomulam/zp*sat_x;
    rate[o+3] -= inv_hx*lam/zp*sat_x;
    rate[o+4] -= inv_hx*mu/zs*sat_y;
}

inline void boundary_y(device float* rate, device const float* state,
                       uint i, uint j, uint ny, float rho, float twomulam,
                       float mu, float inv_hy, float reflection, float sign) {
    float cp = sqrt(twomulam / rho);
    float cs = sqrt(mu / rho);
    float zp = rho * cp;
    float zs = rho * cs;
    float lam = twomulam - 2.0f * mu;
    uint o = offset3(i, j, 0, ny);
    float vx = state[o], vy = state[o+1], syy = state[o+3], sxy = state[o+4];
    float sat_x = 0.5f*(zs*vx+sign*sxy)
                - reflection*0.5f*(zs*vx-sign*sxy);
    float sat_y = 0.5f*(zp*vy+sign*syy)
                - reflection*0.5f*(zp*vy-sign*syy);
    rate[o] -= inv_hy/rho*sat_x;
    rate[o+1] -= inv_hy/rho*sat_y;
    rate[o+2] -= sign*inv_hy*lam/zp*sat_y;
    rate[o+3] -= sign*inv_hy*twomulam/zp*sat_y;
    rate[o+4] -= sign*inv_hy*mu/zs*sat_x;
}

inline void interface_left(device float* rate_l, device const float* left,
                           device const float* right, uint i, uint j, uint ny,
                           float rho, float twomulam, float mu, float inv_hx) {
    float cp=sqrt(twomulam/rho), cs=sqrt(mu/rho), zp=rho*cp, zs=rho*cs;
    float lam=twomulam-2.0f*mu;
    uint ol=offset3(i,j,0,ny), orr=offset3(0,j,0,ny);
    float vx_l=left[ol], vy_l=left[ol+1], tx_l=left[ol+2], ty_l=left[ol+4];
    float vx_r=right[orr], vy_r=right[orr+1], tx_r=right[orr+2], ty_r=right[orr+4];
    float qx=zp*vx_l-tx_l, px=zp*vx_r+tx_r, txh=0.5f*(px-qx);
    float qy=zs*vy_l-ty_l, py=zs*vy_r+ty_r, tyh=0.5f*(py-qy);
    float vxm=(px-txh)/zp, vym=(py-tyh)/zs;
    float dp=0.5f*(zp*vx_l+tx_l)-0.5f*(zp*vxm+txh);
    float ds=0.5f*(zs*vy_l+ty_l)-0.5f*(zs*vym+tyh);
    rate_l[ol]-=inv_hx/rho*dp; rate_l[ol+1]-=inv_hx/rho*ds;
    rate_l[ol+2]-=inv_hx*twomulam/zp*dp;
    rate_l[ol+3]-=inv_hx*lam/zp*dp; rate_l[ol+4]-=inv_hx*mu/zs*ds;
}

inline void interface_right(device float* rate_r, device const float* left,
                            device const float* right, uint il, uint j, uint ny,
                            float rho, float twomulam, float mu, float inv_hx) {
    float cp=sqrt(twomulam/rho), cs=sqrt(mu/rho), zp=rho*cp, zs=rho*cs;
    float lam=twomulam-2.0f*mu;
    uint ol=offset3(il,j,0,ny), orr=offset3(0,j,0,ny);
    float vx_l=left[ol], vy_l=left[ol+1], tx_l=left[ol+2], ty_l=left[ol+4];
    float vx_r=right[orr], vy_r=right[orr+1], tx_r=right[orr+2], ty_r=right[orr+4];
    float qx=zp*vx_l-tx_l, px=zp*vx_r+tx_r, txh=0.5f*(px-qx);
    float qy=zs*vy_l-ty_l, py=zs*vy_r+ty_r, tyh=0.5f*(py-qy);
    float vxp=(qx+txh)/zp, vyp=(qy+tyh)/zs;
    float dp=0.5f*(zp*vx_r-tx_r)-0.5f*(zp*vxp-txh);
    float ds=0.5f*(zs*vy_r-ty_r)-0.5f*(zs*vyp-tyh);
    rate_r[orr]-=inv_hx/rho*dp; rate_r[orr+1]-=inv_hx/rho*ds;
    rate_r[orr+2]+=inv_hx*twomulam/zp*dp;
    rate_r[orr+3]+=inv_hx*lam/zp*dp; rate_r[orr+4]+=inv_hx*mu/zs*ds;
}

inline void source_add(device float* rate, device const float* source_vector,
                       uint i, uint j, uint ny, float x, float y, float time,
                       float x0, float y0, float t0, float duration,
                       float moment, float dx, float dy) {
    if (moment == 0.0f) return;
    float sx=2.0f*dx, sy=2.0f*dy;
    float norm=rsqrt(2.0f*M_PI_F*sx*sx)*rsqrt(2.0f*M_PI_F*sy*sy)
              *rsqrt(2.0f*M_PI_F*duration*duration);
    float value=moment*norm*exp(-(x-x0)*(x-x0)/(2.0f*sx*sx))
              *exp(-(y-y0)*(y-y0)/(2.0f*sy*sy))
              *exp(-(time-t0)*(time-t0)/(2.0f*duration*duration));
    uint o=offset3(i,j,0,ny);
    for(uint k=0;k<5;k++) rate[o+k]+=source_vector[k]*value;
}

kernel void fused_rate(
    device float* rate_l, device float* rate_r,
    device const float* left, device const float* right,
    device const float* source_vector,
    device const float* closure, device const float* interior,
    constant uint& nx, constant uint& ny,
    constant uint& closure_rows, constant uint& closure_width,
    constant uint& radius, constant uint& fd_order,
    constant float& dx, constant float& dy,
    constant float& rho, constant float& twomulam, constant float& mu,
    constant float& r_x_left, constant float& r_x_right,
    constant float& r_surface, constant float& r_depth,
    constant float& time, constant float& x0, constant float& y0,
    constant float& t0, constant float& duration, constant float& moment,
    uint idx [[thread_position_in_grid]]) {
    uint points=nx*ny;
    if(idx>=points) return;
    uint i=idx/ny, j=idx-i*ny;
    float inv_dx=1.0f/dx, inv_dy=1.0f/dy;
    float h11 = fd_order == 2 ? 0.5f
                : (fd_order == 4 ? 17.0f/48.0f : 13649.0f/43200.0f);
    float inv_hx=1.0f/(h11*dx), inv_hy=1.0f/(h11*dy);
    base_rate(rate_l,left,closure,interior,i,j,nx,ny,
              closure_rows,closure_width,radius,
              inv_dx,inv_dy,rho,twomulam,mu);
    base_rate(rate_r,right,closure,interior,i,j,nx,ny,
              closure_rows,closure_width,radius,
              inv_dx,inv_dy,rho,twomulam,mu);
    if(i==0) boundary_x_left(rate_l,left,j,ny,rho,twomulam,mu,inv_hx,r_x_left);
    if(i==nx-1) boundary_x_right(rate_r,right,i,j,ny,rho,twomulam,mu,inv_hx,r_x_right);
    if(j==0) {
        boundary_y(rate_l,left,i,j,ny,rho,twomulam,mu,inv_hy,r_surface,-1.0f);
        boundary_y(rate_r,right,i,j,ny,rho,twomulam,mu,inv_hy,r_surface,-1.0f);
    }
    if(j==ny-1) {
        boundary_y(rate_l,left,i,j,ny,rho,twomulam,mu,inv_hy,r_depth,1.0f);
        boundary_y(rate_r,right,i,j,ny,rho,twomulam,mu,inv_hy,r_depth,1.0f);
    }
    if(i==nx-1) interface_left(rate_l,left,right,i,j,ny,rho,twomulam,mu,inv_hx);
    if(i==0) interface_right(rate_r,left,right,nx-1,j,ny,rho,twomulam,mu,inv_hx);
    float x_left=-(nx-1)*dx+i*dx, x_right=i*dx, y=j*dy;
    if(fabs(x0)<=0.5f*dx) {
        source_add(rate_l,source_vector,i,j,ny,x_left,y,time,x0,y0,t0,duration,0.5f*moment,dx,dy);
        source_add(rate_r,source_vector,i,j,ny,x_right,y,time,x0,y0,t0,duration,0.5f*moment,dx,dy);
    } else if(x0<0.0f) {
        source_add(rate_l,source_vector,i,j,ny,x_left,y,time,x0,y0,t0,duration,moment,dx,dy);
    } else {
        source_add(rate_r,source_vector,i,j,ny,x_right,y,time,x0,y0,t0,duration,moment,dx,dy);
    }
}

kernel void stage_update(
    device float* stage_l, device float* stage_r,
    device const float* state_l, device const float* state_r,
    device const float* rate_l, device const float* rate_r,
    device float* acc_l, device float* acc_r,
    constant float& stage_scale, constant float& weight,
    constant uint& initialize, constant uint& count,
    uint idx [[thread_position_in_grid]]) {
    if(idx>=count) return;
    if(initialize!=0) {
        acc_l[idx]=weight*rate_l[idx]; acc_r[idx]=weight*rate_r[idx];
    } else {
        acc_l[idx]+=weight*rate_l[idx]; acc_r[idx]+=weight*rate_r[idx];
    }
    if(stage_scale!=0.0f) {
        stage_l[idx]=state_l[idx]+stage_scale*rate_l[idx];
        stage_r[idx]=state_r[idx]+stage_scale*rate_r[idx];
    }
}

kernel void finalize_rk(
    device float* state_l, device float* state_r,
    device const float* acc_l, device const float* acc_r,
    constant float& scale, constant uint& count,
    uint idx [[thread_position_in_grid]]) {
    if(idx>=count) return;
    state_l[idx]+=scale*acc_l[idx]; state_r[idx]+=scale*acc_r[idx];
}
"""


@lru_cache(maxsize=1)
def library():
    import torch

    compile_shader = getattr(torch.mps, "compile_shader", None)
    if compile_shader is None:
        raise RuntimeError(
            "WaveQLab MPS Metal kernels require torch.mps.compile_shader, "
            f"which is not in this PyTorch build (torch {torch.__version__}). "
            "Upgrade to PyTorch >= 2.12 (package extra: mps), for example:\n"
            "  pip install --upgrade 'torch>=2.12'\n"
            "Then re-run with: --backend mps --precision float32"
        )
    return compile_shader(SOURCE)
