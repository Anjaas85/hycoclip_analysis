"""Repo Lorentz exponential map with a stable squared geodesic distance.

Only spatial components are stored by the repo. The exact identity
  cosh(sqrt(c)*d)-1 = c/2*(||X-Y||^2-(tX-tY)^2)
avoids subtracting 1 from a nearly unit Lorentz inner product. Rationalizing
(tX-tY) avoids subtraction of large near-equal times at small curvature.
For delta near zero acosh(1+delta)^2 has analytic continuation
2*delta-delta^2/3+4*delta^3/45; the O(delta^4) remainder is below float32
roundoff at our switch (1e-4). This is a documented stability treatment of
the same metric, not a change of metric for the flat control.

At dimensionless radii above 4, radial_distance2 evaluates the same Lorentz
cosh law with negative exponentials and a log scale, avoiding the native
exp_map0 hard cap and large-coordinate cancellation. The low-radius path
continues to reuse the repo exponential map.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from hycoclip import lorentz as L


def euclidean2(x, y):
    return (x.square().sum(-1, keepdim=True) + y.square().sum(-1)[None] - 2*x@y.T).clamp_min(0)


def lift(x, c):
    if not torch.isfinite(x).all():
        raise FloatingPointError('Nonfinite tangent features')
    if float(x.detach().norm(dim=-1).max())*math.sqrt(c) >= math.asinh(2**15):
        raise FloatingPointError('Repo exp_map0 would saturate; diagnose before continuing')
    return L.exp_map0(x, c)


def spatial_distance2(x, y, c):
    nx = x.square().sum(-1, keepdim=True)
    ny = y.square().sum(-1)[None]
    tx, ty = (1/c+nx).sqrt(), (1/c+ny).sqrt()
    dt = (nx-ny)/(tx+ty)
    delta = (0.5*c*(euclidean2(x,y)-dt.square())).clamp_min(0)
    # Keep the unused sqrt branch away from zero: torch.where evaluates both.
    safe = delta.clamp_min(1e-4)
    large = 4*torch.asinh(torch.sqrt(safe/2)).square()
    small = 2*delta-delta.square()/3+4*delta.pow(3)/45
    return torch.where(delta<1e-4, small, large)/c


def _scaled_sinhc(a):
    # exp(-a)*sinh(a)/a, including its analytic value/derivative at zero.
    safe=a.clamp_min(1e-3)
    ordinary=-torch.expm1(-2*safe)/(2*safe)
    series=1-a+2*a.square()/3-a.pow(3)/3+2*a.pow(4)/15
    return torch.where(a<1e-3,series,ordinary)


def radial_distance2(x,y,c):
    """Exact Lorentz cosh law, exponentially rescaled before taking logs.

    a=sqrt(c)||x||, b=sqrt(c)||y||, q=c/2*(||x-y||²-(||x||-||y||)²).
    delta=cosh(sqrt(c)d)-1. Then, exactly,
      exp(-a-b)*delta = (exp(-a)-exp(-b))²/2
                        + q*(exp(-a)sinh(a)/a)*(exp(-b)sinh(b)/b).
    Only negative exponentials are materialized; large lifted coordinates never
    overflow or hit the repo's sinh cap. This computes the SAME metric, not an
    approximation or a switch to Euclidean distance at large radii.
    """
    rx=x.norm(dim=-1,keepdim=True)
    ry=y.norm(dim=-1)[None]
    a,b=math.sqrt(c)*rx,math.sqrt(c)*ry
    # Direct coordinate differences avoid cancellation and nondeterministic cdist backward.
    e=(x[:,None,:]-y[None,:,:]).square().sum(-1)
    q=(c/2*(e-(rx-ry).square())).clamp_min(0)
    scaled=(torch.exp(-a)-torch.exp(-b)).square()/2+q*_scaled_sinhc(a)*_scaled_sinhc(b)
    logdelta=a+b+torch.log(scaled.clamp_min(torch.finfo(x.dtype).tiny))
    bounded=torch.exp(logdelta.clamp(max=12))
    small=2*bounded-bounded.square()/3+4*bounded.pow(3)/45
    moderate=4*torch.asinh(torch.sqrt(bounded.clamp_min(1e-4)/2)).square()
    lower=torch.where(bounded<1e-4,small,moderate)
    inv=torch.exp(-logdelta.clamp_min(12))
    upper=(logdelta+torch.log1p(inv+torch.sqrt(1+2*inv))).square()
    result=torch.where(logdelta<=12,lower,upper)
    # The rescaled expression can underflow only for coincident/collinear very
    # large points; their exact radial distance remains representable.
    result=torch.where(scaled==0,(a-b).square(),result)
    return result/c


def distance2(x, y, c):
    if c==0:
        return euclidean2(x,y)
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise FloatingPointError('Nonfinite tangent features')
    # Below radius 4 reuse the repo exp and stable spatial formula. Above it,
    # the equivalent rescaled cosh law avoids ambient cancellation and the cap.
    low=(math.sqrt(c)*x.detach().norm(dim=-1)<=4)
    if float(math.sqrt(c)*y.detach().norm(dim=-1).max())>4:
        return radial_distance2(x,y,c)
    if bool(low.all()):
        return spatial_distance2(lift(x,c),lift(y,c),c)
    if not bool(low.any()):
        return radial_distance2(x,y,c)
    out=x.new_empty((len(x),len(y)))
    out[low]=spatial_distance2(lift(x[low],c),lift(y,c),c)
    out[~low]=radial_distance2(x[~low],y,c)
    return out


class Adapter(nn.Module):
    def __init__(self, dim, seed, width=64):
        super().__init__()
        # Independent of preceding model construction or condition/schedule.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.w1 = nn.Linear(dim,width,bias=False)
            self.w2 = nn.Linear(width,dim,bias=False)
            nn.init.zeros_(self.w2.weight)

    def forward(self,x):
        return x+self.w2(F.gelu(self.w1(x)))


def diagnostics(x, text, c):
    with torch.no_grad():
        radius = x.norm(dim=-1)
        out = {'tangent_radius_mean':float(radius.mean()),'tangent_radius_std':float(radius.std()),'tangent_radius_histogram':torch.histc(radius.cpu(),bins=12,min=0,max=12).int().tolist(),
               'tangent_radius_above_histogram_max':int((radius>12).sum()),
               'tangent_radius_quantiles': torch.quantile(radius, torch.tensor([0.,.25,.5,.75,1.],device=x.device)).tolist(),
               'finite': bool(torch.isfinite(x).all())}
        if c:
            # Diagnostics lift in float64 without the native implementation's
            # cap. Large ambient coordinates are inherently ill-conditioned;
            # record both absolute and scale-normalized constraint residuals.
            xd=x.double()
            rc=math.sqrt(c)*xd.norm(dim=-1,keepdim=True)
            sd=torch.where(rc>1e-8,torch.sinh(rc)/rc.clamp_min(1e-8),torch.ones_like(rc))*xd
            expected_time=torch.cosh(rc.squeeze(-1))/math.sqrt(c)
            t = (1/c+sd.square().sum(-1)).sqrt()
            err = (-expected_time.square()+sd.square().sum(-1)+1/c).abs()
            d = distance2(x,text,c)
            e = euclidean2(x,text)
            out.update({'sqrt_c_radius_quantiles': (math.sqrt(c)*torch.quantile(radius,torch.tensor([0.,.25,.5,.75,1.],device=x.device))).tolist(),
                        'manifold_max_absolute_error_float64': float(err.max()),
                        'manifold_max_relative_error_float64':float((err/(expected_time.square()+sd.square().sum(-1)+1/c)).max()),
                        'above_native_exp_cap_fraction':float((math.sqrt(c)*radius>=math.asinh(2**15)).float().mean()),
                        'exp_time_max_relative_error':float(((t-torch.cosh(math.sqrt(c)*x.double().norm(dim=-1))/math.sqrt(c)).abs()/t).max()),
                        'distance_relative_difference_mean': float(((d-e).abs()/(e+1e-8)).mean()),
                        'distance_absolute_difference_mean': float((d-e).abs().mean()),
                        'distance_prediction_agreement_euclidean': float((d.argmin(-1)==e.argmin(-1)).float().mean())})
        return out
